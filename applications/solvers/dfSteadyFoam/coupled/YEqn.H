{

    // PETSc may initialize MPI in a serial process. Only parallel
    // OpenFOAM runs have an MPI_COMM_FOAM communicator.
    if (Pstream::parRun()) MPI_Barrier(PstreamGlobals::MPI_COMM_FOAM);
    combustion->correct();
    if (Pstream::parRun()) MPI_Barrier(PstreamGlobals::MPI_COMM_FOAM);

    volScalarField Yt(0.0*Y[0]);

    forAll(Y, i)
    {
        if (i != inertIndex)
        {
            volScalarField& Yi = Y[i];

            // For Unity Lewis transport, dfChemistryModel sets rhoD_i=alpha.
            // Adding mut/Sct therefore gives a species diffusion coefficient
            // consistent with the molecular energy diffusivity while retaining
            // an independently controlled turbulent Schmidt number.  Preserve
            // the legacy muEff model for other transport selections until their
            // species-dependent correction flux is included.
            tmp<volScalarField> tSpeciesDiffusivity
            (
                useUnityLewisSpeciesDiffusion
              ? chemistry->rhoD(i) + turbulence->mut()/Sct
              : turbulence->muEff()
            );

            surfaceScalarField YiDeferredFlux
            {
                IOobject
                (
                    "YiDeferredFlux_" + Yi.name(),
                    runTime.timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE,
                    false
                ),
                0.0*phi
            };

            tmp<fvScalarMatrix> tYiConvection;
            if (legacyScalarUpwind)
            {
                tYiConvection =
                    fvm::div(phi, Yi, "div(phi,Yi_h)");
            }
            else if (deferredScalarConvection)
            {
                const tmp<surfaceScalarField> tYiHighOrder =
                    mvConvection->interpolate(phi, Yi);
                const tmp<surfaceScalarField> tYiUpwind =
                    upwindScalarConvection->interpolate(phi, Yi);
                YiDeferredFlux =
                    phi*(tYiHighOrder() - tYiUpwind());

                if (highOrderTermRelaxation < 1.0)
                {
                    surfaceScalarField& relaxedFlux =
                        relaxedYiDeferredFlux[i];
                    relaxedFlux =
                        (1.0 - highOrderTermRelaxation)*relaxedFlux
                      + highOrderTermRelaxation*YiDeferredFlux;

                    if (reportHighOrderTermRelaxation)
                    {
                        const scalar maxRaw =
                            max(mag(YiDeferredFlux)).value();
                        const scalar maxLag =
                            max(mag(relaxedFlux - YiDeferredFlux)).value();
                        Info<< "Species HOTR " << Yi.name()
                            << ": max raw flux = " << maxRaw
                            << ", relative lag = "
                            << maxLag/(maxRaw + VSMALL) << endl;
                    }

                    YiDeferredFlux = relaxedFlux;
                }
                tYiConvection =
                    upwindScalarConvection->fvmDiv(phi, Yi);
            }
            else
            {
                tYiConvection = mvConvection->fvmDiv(phi, Yi);
                if (boundedScalarConvection)
                {
                    tYiConvection.ref() -=
                        fvm::Sp(fvc::surfaceIntegrate(phi), Yi);
                }
            }

            fvScalarMatrix YiEqn
            (
                tYiConvection
              + fvc::div(YiDeferredFlux)
              - fvm::laplacian(tSpeciesDiffusivity(), Yi)
             ==
                combustion->R(Yi)
              + fvOptions(rho, Yi)
            );

            audit.captureSpecies(i,YiEqn);
            YiEqn.relax();
            fvOptions.constrain(YiEqn);

            YiEqn.solve("Yi");
            fvOptions.correct(Yi);

            if (conservationAuditEnabled)
                Info<< "AuditClip species=" << Yi.name() << " minBefore=" << gMin(Yi.primitiveField())
                    << " incrementVolumeL1=" << gSum(mesh.V()*max(-Yi.primitiveField(),scalar(0))) << endl;
            Yi.max(0.0);
            Yt += Yi;
        }
    }

    if (conservationAuditEnabled)
        Info<< "AuditInert nonInertSumMax=" << gMax(Yt.primitiveField()) << endl;
    Y[inertIndex] = scalar(1) - Yt;
    Y[inertIndex].max(0.0);

    if (simple.dict().lookupOrDefault<Switch>
        ("reportSpeciesFluxConsistency", false))
    {
        surfaceScalarField summedSpeciesFlux
        (
            IOobject
            (
                "summedSpeciesFlux",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            mesh,
            dimensionedScalar("zero", phi.dimensions(), 0.0)
        );

        forAll(Y, i)
        {
            if (legacyScalarUpwind)
            {
                summedSpeciesFlux +=
                    fvc::flux(phi, Y[i], "div(phi,Yi_h)");
            }
            else
            {
                summedSpeciesFlux +=
                    phi*mvConvection->interpolate(phi, Y[i]);
            }
        }

        scalar maxFlux = max(mag(phi)).value();
        scalar maxFluxDefect =
            max(mag(summedSpeciesFlux - phi)).value();
        Info<< "Species face-flux consistency: max |sum(phi Yi)-phi|/"
            << "max|phi| = " << maxFluxDefect/(maxFlux + VSMALL)
            << endl;
    }
}
