if (Sct <= SMALL)
{
    FatalErrorInFunction
        << "Sct must be greater than zero, but is " << Sct
        << exit(FatalError);
}

const Switch speciesDiffusionEnthalpyCorrection
(
    chemistry->lookupOrDefault<Switch>
    (
        "speciesDiffusionEnthalpyCorrection",
        true
    )
);
const Switch logSpeciesDiffusionEnthalpyCorrection
(
    chemistry->lookupOrDefault<Switch>
    (
        "logSpeciesDiffusionEnthalpyCorrection",
        false
    )
);

Info<< "Species-diffusion enthalpy correction: "
    << (speciesDiffusionEnthalpyCorrection ? "on" : "off") << endl;

const word speciesTransportModel
(
    chemistry->lookup("transportModel")
);
const bool useUnityLewisSpeciesDiffusion =
    speciesTransportModel == "UnityLewis";

Info<< "Species diffusion model: "
    << (useUnityLewisSpeciesDiffusion
      ? "UnityLewis: rhoD_i + mut/Sct"
      : "legacy: muEff")
    << ", Sct=" << Sct << endl;

if (simple.dict().lookupOrDefault<Switch>("diagnosticElementTransportOnly", false))
{
    const auto gas=const_cast<CanteraMixture&>(chemistry->mixture()).CanteraGas();
    const auto carbon=gas->elementIndex("C");
    volScalarField z
    (
        IOobject("carbonMassFraction",runTime.timeName(),mesh,
                 IOobject::NO_READ,IOobject::NO_WRITE,false),0.0*Y[0]
    );
    volScalarField D
    (
        IOobject("diagnosticD",runTime.timeName(),mesh,
                 IOobject::NO_READ,IOobject::NO_WRITE,false),
        chemistry->rhoD(0)+turbulence->mut()/Sct
    );
    surfaceScalarField flux
    (
        IOobject("carbonFlux",runTime.timeName(),mesh,
                 IOobject::NO_READ,IOobject::NO_WRITE,false),0.0*phi
    );
    forAll(Y,i)
    {
        const auto s=gas->speciesIndex(Y[i].name());
        const scalar weight=gas->nAtoms(s,carbon)*gas->atomicWeight(carbon)
                           /gas->molecularWeight(s);
        if (weight == 0) continue;
        z+=weight*Y[i];
        flux+=weight*(fvc::flux(phi,Y[i],"div(phi,Yi_h)")
            -fvc::interpolate(D)*fvc::snGrad(Y[i])*mesh.magSf());
    }
    volScalarField rc
    (
        IOobject("carbonTransportResidual",runTime.timeName(),mesh,
                 IOobject::NO_READ,IOobject::NO_WRITE,false),
        fvc::div(flux)
    );
    z.write(); rc.write();
    const scalar maxLocal=gMax(mag(rc.primitiveField()));
    const scalar maxIntegrated=gMax(mesh.V()*mag(rc.primitiveField()));
    scalarField bins(30,0);
    const scalar xmin=mesh.bounds().min().x();
    const scalar xmax=mesh.bounds().max().x();
    forAll(rc,c)
    {
        const label bin=min(label(29),max(label(0),
            label(30*(mesh.C()[c].x()-xmin)/(xmax-xmin))));
        bins[bin]+=mesh.V()[c]*mag(rc[c]);
        if (mag(rc[c])==maxLocal || mesh.V()[c]*mag(rc[c])==maxIntegrated)
            Pout<< "Carbon hotspot: cell=" << c << " position=" << mesh.C()[c]
                << " residual=" << rc[c] << " V=" << mesh.V()[c]
                << " T=" << T[c] << " U=" << U[c] << " rho=" << rho[c]
                << " Zc=" << z[c] << endl;
    }
    Info<< "Carbon transport L1=" << gSum(mesh.V()*mag(rc.primitiveField()))
        << " maxLocal=" << maxLocal << " maxCellIntegral=" << maxIntegrated << endl;
    forAll(bins,b)
    {
        reduce(bins[b],sumOp<scalar>());
        Info<< "Carbon bin x=" << xmin+(b+0.5)*(xmax-xmin)/30
            << " L1=" << bins[b] << endl;
    }
    Info<< "Read-only equation diagnostic complete; no PDE/chemistry integration" << endl;
    return 0;
}


petscUPCoupledSolver upSolver
(
    mesh, simple.dict(), solveAbsolutePressure, U, rho
);
conservationAuditEnabled = simple.dict().lookupOrDefault<Switch>("conservationAudit",false);
conservationAudit audit(mesh,chemistry->mixture(),Y);
Info<< "Explicit raw species normalization: on, independent of AA" << endl;
scalarAndersonMixer scalarMixer(mesh, simple.dict(), solveAbsolutePressure);
scalarMixer.initialiseElementProjection(chemistry->mixture(),Y);
const bool legacyScalarUpwind =
    isLegacyBoundedGaussUpwind(mesh, "div(phi,Yi_h)");
const bool boundedScalarConvection =
    divSchemeStartsWith(mesh, "div(phi,Yi_h)", "bounded");
const bool boundedMomentumConvection =
    divSchemeStartsWith(mesh, "div(phi,U)", "bounded");
const bool legacyMomentumUpwind =
    isLegacyBoundedGaussUpwind(mesh, "div(phi,U)");
const bool deferredScalarConvection =
    boundedScalarConvection && !legacyScalarUpwind;
const bool deferredMomentumConvection =
    boundedMomentumConvection && !legacyMomentumUpwind;
const scalar highOrderTermRelaxation =
    simple.dict().lookupOrDefault<scalar>
    (
        "highOrderTermRelaxation",
        1.0
    );
const bool reportHighOrderTermRelaxation =
    simple.dict().lookupOrDefault<bool>
    (
        "reportHighOrderTermRelaxation",
        false
    );

if
(
    highOrderTermRelaxation <= 0
 || highOrderTermRelaxation > 1
)
{
    FatalIOErrorInFunction(simple.dict())
        << "highOrderTermRelaxation must satisfy "
        << "0 < highOrderTermRelaxation <= 1"
        << exit(FatalIOError);
}

if
(
    !isGaussLinearGradient(mesh, "grad(p)")
 || !isLinearInterpolation(mesh, "interpolate(U)")
 || !isLinearInterpolation(mesh, "interpolate(rho)")
 || !isCorrectedSnGrad(mesh, "snGrad(p)")
)
{
    FatalErrorInFunction
        << "The current PETSc pressure/MWI Jacobian requires "
        << "grad(p) Gauss linear and linear interpolation of U and rho. "
        << "The pressure snGrad scheme must be corrected. "
        << "Only divSchemes may be changed to higher order."
        << exit(FatalError);
}

Info<< "Scalar convection implementation: "
    << (legacyScalarUpwind
      ? "legacy bounded Gauss upwind"
      : "shared multivariate frozen-limiter") << nl
    << "Momentum MWI diagonal: "
    << "OpenFOAM UEqn.A()" << nl
    << "Second-order convection linearisation: scalars="
    << (deferredScalarConvection
      ? "bounded-upwind implicit plus frozen deferred correction"
      : "configured operator")
    << ", momentum="
    << (deferredMomentumConvection
      ? "bounded-upwind implicit plus frozen deferred correction"
      : "configured operator") << nl
    << "High-order-term relaxation: "
    << highOrderTermRelaxation
    << ((deferredScalarConvection || deferredMomentumConvection)
      ? ""
      : " (inactive for the selected schemes)") << endl;

PtrList<surfaceScalarField> relaxedYiDeferredFlux(Y.size());
autoPtr<surfaceScalarField> relaxedHeDeferredFlux(nullptr);
if (deferredScalarConvection && highOrderTermRelaxation < 1.0)
{
    forAll(Y, specieI)
    {
        relaxedYiDeferredFlux.set
        (
            specieI,
            new surfaceScalarField
            (
                IOobject
                (
                    "relaxedYiDeferredFlux_" + Y[specieI].name(),
                    runTime.timeName(),
                    mesh,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE
                ),
                0.0*phi
            )
        );
    }

    relaxedHeDeferredFlux.reset
    (
        new surfaceScalarField
        (
            IOobject
            (
                "relaxedHeDeferredFlux",
                runTime.timeName(),
                mesh,
                IOobject::READ_IF_PRESENT,
                IOobject::AUTO_WRITE
            ),
            0.0*phi*fvc::interpolate(thermo.he())
        )
    );
}

Info<< "\nStarting PETSc-coupled steady-state loop\n" << endl;

while (simple.loop(runTime))
{
    Info<< "Iteration = " << runTime.timeName() << nl << endl;
    const label auditInterval = max(label(1),
        simple.dict().lookupOrDefault<label>("conservationAuditInterval", 1));
    conservationAuditEnabled =
        simple.dict().lookupOrDefault<Switch>("conservationAudit", false)
     && (runTime.timeIndex() == 1 || runTime.timeIndex()%auditInterval == 0);
    // Use the flow density accepted by the preceding U-p correction.
    dynamic_cast<rhoThermo&>(thermo).rho() = rho;
    audit.begin(Y);

    if (scalarMixer.active() && scalarMixer.conservationMetric())
    {
        // Additional least-squares observations, NOT additional PDE solves.
        // Use accepted-input physical balances; the weights are fixed at
        // initialization. The extrapolated variables themselves are unchanged.
        if (!legacyScalarUpwind || !useUnityLewisSpeciesDiffusion)
            FatalErrorInFunction << "Conservation-metric prototype requires "
                << "common upwind and UnityLewis diffusion" << exit(FatalError);
        volScalarField Z
        (
            IOobject("aaCarbon",runTime.timeName(),mesh,
                IOobject::NO_READ,IOobject::NO_WRITE,false),
            mesh,dimensionedScalar("zero",dimless,0)
        );
        const auto gas=const_cast<CanteraMixture&>(chemistry->mixture()).CanteraGas();
        const auto carbon=gas->elementIndex("C");
        if (carbon==Cantera::npos)
            FatalErrorInFunction << "Carbon diagnostic requested without carbon"
                << exit(FatalError);
        forAll(Y,i)
        {
            const auto s=gas->speciesIndex(Y[i].name());
            Z+=gas->nAtoms(s,carbon)*gas->atomicWeight(carbon)
                /gas->molecularWeight(s)*Y[i];
        }
        const volScalarField massResidual(fvc::div(phi));
        const volScalarField carbonResidual
        (
            fvc::div(fvc::flux(phi,Z,"div(phi,Yi_h)"))
           -fvc::laplacian(chemistry->rhoD(0)+turbulence->mut()/Sct,Z)
        );
        scalarField metrics(2*mesh.nCells(),0);
        forAll(Z,c)
        {
            metrics[c]=massResidual[c];
            metrics[mesh.nCells()+c]=carbonResidual[c];
        }
        scalarMixer.setConservationResidual(metrics);
    }

    if (scalarMixer.active())
    {
        scalarMixer.begin(thermo.he(), Y);
    }

    // rho and phi are consistent on entry.  Preserve that density so the
    // convective part of phi can be brought to the new thermochemical
    // density after the segregated Y/ha update.  The difference update
    // deliberately retains the MWI pressure flux already present in phi.
    const volScalarField rhoBeforeThermochemicalUpdate
    (
        IOobject
        (
            "rhoBeforeThermochemicalUpdate",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        rho
    );

    if
    (
        combModelName != "ESF"
     && combModelName != "flareFGM"
     && combModelName != "DeePFGM"
     && combModelName != "FSD"
    )
    {
        // Preserve the existing first-order assembly literally.  For any
        // higher-order scalar scheme, construct one multivariate operator
        // and reuse its frozen face weights for every species and he.
        tmp<fv::convectionScheme<scalar>> mvConvection;
        tmp<fv::convectionScheme<scalar>> upwindScalarConvection;
        if (!legacyScalarUpwind)
        {
            ITstream& schemeData = mesh.divScheme("div(phi,Yi_h)");
            schemeData.rewind();
            if (boundedScalarConvection)
            {
                schemeData.tokenIndex() = 1;
            }
            mvConvection = fv::convectionScheme<scalar>::New
            (
                mesh,
                fields,
                phi,
                schemeData
            );
            schemeData.rewind();

            if (deferredScalarConvection)
            {
                IStringStream upwindSchemeData
                (
                    "bounded Gauss upwind"
                );
                upwindScalarConvection =
                    fv::convectionScheme<scalar>::New
                    (
                        mesh,
                        phi,
                        upwindSchemeData
                    );
            }
        }

        // For absolute enthalpy, assemble the energy equation from the
        // thermodynamically consistent state recovered at the end of the
        // previous outer iteration.  YEqn changes composition while the
        // cached T and transport properties remain unchanged until
        // correctThermo() below; solving energy first avoids assembling
        // EEqn from that mixed old-property/new-composition state without
        // adding another thermodynamic-property sweep.
        // Freeze the thermodynamic state through the separate transport
        // solves. YEqn evaluates combustion once before the species loop.
        #include "coupled/EEqn.H"
        #include "coupled/YEqn.H"

        {
            scalar sumError = 0;
            forAll(T, celli)
            {
                scalar sumY = 0;
                forAll(Y, i) sumY += Y[i][celli];
                // max() alone can hide a quiet NaN. Mark any non-finite
                // sum invalid before the parallel maximum reduction.
                sumError = std::isfinite(sumY)
                    ? max(sumError, mag(sumY - 1)) : GREAT;
            }
            reduce(sumError, maxOp<scalar>());
            const scalar tolerance = simple.dict().lookupOrDefault<scalar>
                ("speciesSumTolerance", 1e-7);
            Info<< "Species sum check: maxError=" << sumError
                << " tolerance=" << tolerance << endl;
            if (simple.dict().lookupOrDefault<Switch>("strictSpeciesSum", false)
                && (!std::isfinite(sumError) || sumError > tolerance))
            {
                FatalErrorInFunction << "Raw species sum violates tolerance: "
                    << sumError << exit(FatalError);
            }
        }
        autoPtr<volScalarField> auditD;
        if (conservationAuditEnabled)
        {
            audit.raw(Y, thermo.he());
            auditD.reset(new volScalarField
            (
                IOobject("auditD", runTime.timeName(), mesh,
                    IOobject::NO_READ, IOobject::NO_WRITE, false),
                chemistry->rhoD(0) + turbulence->mut()/Sct
            ));
            audit.report("raw", Y, thermo.he(), rho, phi, auditD(), *chemistry);
        }
        // Always measure the raw defect before normalising, even without AA.
        normaliseSpecies(Y);
        if (!scalarMixer.coupledFlow())
        {
            scalarMixer.mix(thermo.he(), Y, T);
        }
        if (auditD.valid())
        {
            audit.report("mixed", Y, thermo.he(), rho, phi, auditD(), *chemistry);
        }
        chemistry->correctThermo();
        if (auditD.valid())
        {
            audit.report("thermo", Y, thermo.he(), rho, phi, auditD(), *chemistry);
        }
    }
    else
    {
        combustion->correct();
    }

    // Perform exactly one coupled U-p solve after the scalar/enthalpy
    // update, starting from the current EOS density.
    rho = thermo.rho();
    // Mass-flow inlet velocity depends on the current rho patch.  Refresh
    // it before assembling the thermochemical flux predictor.
    U.correctBoundaryConditions();

    const surfaceScalarField thermochemicalFluxCorrection
    (
        IOobject
        (
            "thermochemicalFluxCorrection",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        (
            fvc::interpolate(rho)
          - fvc::interpolate(rhoBeforeThermochemicalUpdate)
        )
       *(fvc::interpolate(U) & mesh.Sf())
    );

    phi += thermochemicalFluxCorrection;

    // The difference update above is exact when only rho changes.  A
    // mass-flow inlet changes U inversely with rho, so restore its defining
    // invariant explicitly before evaluating the continuity residual.
    forAll(mesh.boundary(), patchi)
    {
        if
        (
            U.boundaryField()[patchi].type()
         == "flowRateInletVelocity"
        )
        {
            phi.boundaryFieldRef()[patchi] =
                rho.boundaryField()[patchi]
               *(
                    U.boundaryField()[patchi]
                  & mesh.Sf().boundaryField()[patchi]
                );
        }
    }

    {
        MRF.correctBoundaryVelocity(U);

        tmp<fvVectorMatrix> tMomentumConvection;
        if (deferredMomentumConvection)
        {
            IStringStream upwindSchemeData("bounded Gauss upwind");
            tMomentumConvection =
                fv::convectionScheme<vector>::New
                (
                    mesh,
                    phi,
                    upwindSchemeData
                )->fvmDiv(phi, U);
        }
        else
        {
            tMomentumConvection = fvm::div(phi, U);
        }

        tmp<fvVectorMatrix> tUEqn
        (
              tMomentumConvection
            + MRF.DDt(rho, U)
            + turbulence->divDevRhoReff(U)
         ==
            fvOptions(rho, U)
        );

        fvVectorMatrix& UEqn = tUEqn.ref();

        fvOptions.constrain(UEqn);

        // Match OpenFOAM's pressure-velocity coupling: rAU is the inverse
        // of the actual assembled momentum diagonal UEqn.A(). Retaining
        // the bounded convection contribution keeps rAU positive through
        // locally non-solenoidal transonic iterations.
        const volScalarField mwiMomentumDiagonal
        (
            IOobject
            (
                "mwiMomentumDiagonal",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            UEqn.A()
        );

        label nNonPositiveMwiDiagonal = 0;
        forAll(mwiMomentumDiagonal.internalField(), celli)
        {
            const scalar diagonal =
                mwiMomentumDiagonal.internalField()[celli];
            if (diagonal <= 0)
            {
                ++nNonPositiveMwiDiagonal;
            }
        }
        reduce(nNonPositiveMwiDiagonal, sumOp<label>());

        if (nNonPositiveMwiDiagonal)
        {
            FatalErrorInFunction
                << "OpenFOAM UEqn.A() is non-positive in "
                << nNonPositiveMwiDiagonal << " cells"
                << exit(FatalError);
        }

        volScalarField rAU
        (
            IOobject
            (
                "rAU",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            1.0/mwiMomentumDiagonal
        );

        // Preserve the thermodynamic state used to assemble this coupled
        // correction.  Density is accepted only after the caller has
        // applied all boundary and pressure-control changes to p.
        const volScalarField pBeforeCorrection
        (
            IOobject
            (
                "pBeforeCorrection",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            p
        );
        const volScalarField rhoBeforeCorrection
        (
            IOobject
            (
                "rhoBeforeCorrection",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            rho
        );

        upSolver.solve
        (
            UEqn,
            U,
            p,
            rho,
            psi,
            phi,
            rAU,
            pressureControl.refCell()
        );

        U.correctBoundaryConditions();
        p.correctBoundaryConditions();
        fvOptions.correct(U);
        pressureControl.limit(p);
        U.correctBoundaryConditions();
        p.correctBoundaryConditions();

        // thermo.rho() is stored and remains stale until the next
        // correctThermo().  Accept the frozen-(T,Y) EOS response from the
        // actual final pressure, then build the production flux from the
        // same accepted U, p, and rho state.
        autoPtr<volScalarField> aaPressureBase;
        autoPtr<volScalarField> aaDensityBase;
        if (scalarMixer.coupledFlow() && scalarMixer.mix(thermo.he(),Y,T))
        {
            chemistry->correctThermo();
            rho=thermo.rho();
            aaPressureBase.reset(new volScalarField
            (
                IOobject("aaPressureBase",runTime.timeName(),mesh,
                    IOobject::NO_READ,IOobject::NO_WRITE,false),p
            ));
            aaDensityBase.reset(new volScalarField
            (
                IOobject("aaDensityBase",runTime.timeName(),mesh,
                    IOobject::NO_READ,IOobject::NO_WRITE,false),rho
            ));
        }
        upSolver.acceptDensityAndReconstructFlux
        (
            U,
            p,
            aaPressureBase.valid() ? aaPressureBase() : pBeforeCorrection,
            aaDensityBase.valid() ? aaDensityBase() : rhoBeforeCorrection,
            rho,
            psi,
            phi,
            rAU
        );

        if (conservationAuditEnabled)
        {
            volScalarField auditD(IOobject("auditD",runTime.timeName(),mesh,IOobject::NO_READ,IOobject::NO_WRITE,false),chemistry->rhoD(0)+turbulence->mut()/Sct);
            audit.report("flow",Y,thermo.he(),rho,phi,auditD,*chemistry);
        }
    }

    #include "coupled/steadyMassContinuityErrs.H"

    // Diagnostic ablation only: never enable as a production stabilizer.
    if (!simple.dict().lookupOrDefault<Switch>
        ("diagnosticFreezeTurbulence", false))
    {
        turbulence->correct();
    }
    else
    {
        Info<< "DIAGNOSTIC: turbulence frozen; not a physical convergence test" << endl;
    }

    if (conservationAuditEnabled)
    {
        const volScalarField acceptedSpeciesD
        (
            IOobject("acceptedSpeciesD",runTime.timeName(),mesh,
                IOobject::NO_READ,IOobject::NO_WRITE,false),
            chemistry->rhoD(0)+turbulence->mut()/Sct
        );
        audit.report("accepted",Y,thermo.he(),rho,phi,acceptedSpeciesD,*chemistry);
    }

    // Use the same OpenFOAM thermodynamic definition as the MachNo
    // function object.  rho is the pressure-corrected density accepted
    // by the coupled solver, so this diagnostic is consistent with the
    // state used to reconstruct phi.
    const volScalarField Ma
    (
        IOobject
        (
            "Ma", runTime.timeName(), mesh,
            IOobject::NO_READ, IOobject::AUTO_WRITE
        ),
        mag(U)/sqrt(thermo.gamma()*p/rho)
    );
    runTime.write();

    Info<< "min/max(T) = " << min(T).value() << ", "
        << max(T).value() << nl
        << "min/max(p) = " << min(p).value() << ", "
        << max(p).value() << nl
        << "min/max(Ma) = " << min(Ma).value() << ", "
        << max(Ma).value() << nl
        << "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
        << "  ClockTime = " << runTime.elapsedClockTime() << " s"
        << nl << endl;
}
