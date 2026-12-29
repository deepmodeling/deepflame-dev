{
    volScalarField& he = thermo.he();

    tmp<volScalarField> tEnergySource = combustion->Qdot();
    if (he.name() == "ha")
    {
        // Absolute enthalpy already includes chemical formation enthalpy.
        // Some models return a borrowed, const Qdot field.
        tEnergySource = scalar(0)*tEnergySource();
    }

    // alphaEff*grad(he) contains an alphaEff-weighted composition-enthalpy
    // flux because grad(he) = Cp*grad(T) + sum_i(hei_i*grad(Y_i)).
    // Replace that part by the enthalpy carried by the species diffusion
    // fluxes used in YEqn.  For Unity-Lewis transport all species share one
    // diffusivity.  Put that common coefficient on the implicit he Laplacian
    // and explicitly restore only the thermal part.  Algebraically this is
    // identical to the direct correction, but it avoids applying the large
    // formation-enthalpy flux explicitly at a sharp initial composition
    // interface.
    volScalarField alphaEff
    (
        IOobject
        (
            "alphaEffEnergy",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        turbulence->alphaEff()
    );

    volScalarField energyDiffusivity
    (
        IOobject
        (
            "energyDiffusivity",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        alphaEff
    );

    surfaceScalarField hDiffCorrFlux
    (
        IOobject
        (
            "hDiffCorrFlux",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh,
        dimensionedScalar("zero", dimEnergy/dimTime, 0.0)
    );

    if (speciesDiffusionEnthalpyCorrection)
    {
        if (useUnityLewisSpeciesDiffusion)
        {
            energyDiffusivity =
                chemistry->rhoD(0) + turbulence->mut()/Sct;

            tmp<volScalarField> tCp = thermo.Cp();

            hDiffCorrFlux =
                (
                    fvc::interpolate(alphaEff)
                  - fvc::interpolate(energyDiffusivity)
                )
               *fvc::interpolate(tCp())
               *fvc::snGrad(T)
               *mesh.magSf();
        }
        else
        {
            forAll(Y, i)
            {
                tmp<volScalarField> tSpeciesDiffusivity
                (
                    turbulence->muEff()
                );

                hDiffCorrFlux +=
                    fvc::interpolate(absoluteSpeciesEnthalpy(*chemistry, i, 0))
                   *
                    (
                        fvc::interpolate(tSpeciesDiffusivity())
                      - fvc::interpolate(alphaEff)
                    )
                   *fvc::snGrad(Y[i])
                   *mesh.magSf();
            }
        }
    }

    tmp<volScalarField> tHDiffCorrSource = fvc::div(hDiffCorrFlux);
    const volScalarField& hDiffCorrSource = tHDiffCorrSource();

    if
    (
        speciesDiffusionEnthalpyCorrection
     && logSpeciesDiffusionEnthalpyCorrection
    )
    {
        Info<< "Species-diffusion enthalpy correction: max |source| = "
            << max(mag(hDiffCorrSource)).value()
            << " W/m3, integral |source| = "
            << fvc::domainIntegrate(mag(hDiffCorrSource)).value()
            << " W" << endl;
    }

    const word mechanicalEnergyName
    (
        he.name() == "e" ? "mechanicalEnergy" : "K"
    );
    const volScalarField mechanicalEnergy
    (
        mechanicalEnergyName,
        he.name() == "e"
      ? 0.5*magSqr(U) + p/rho
      : 0.5*magSqr(U)
    );

    surfaceScalarField heDeferredFlux
    {
        IOobject
        (
            "heDeferredFlux",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        0.0*phi*fvc::interpolate(he)
    };

    tmp<fvScalarMatrix> tHeConvection;
    if (legacyScalarUpwind)
    {
        tHeConvection = fvm::div(phi, he, "div(phi,Yi_h)");
    }
    else if (deferredScalarConvection)
    {
        const tmp<surfaceScalarField> tHeHighOrder =
            mvConvection->interpolate(phi, he);
        const tmp<surfaceScalarField> tHeUpwind =
            upwindScalarConvection->interpolate(phi, he);
        heDeferredFlux =
            phi*(tHeHighOrder() - tHeUpwind());

        if (highOrderTermRelaxation < 1.0)
        {
            surfaceScalarField& relaxedFlux = relaxedHeDeferredFlux();
            relaxedFlux =
                (1.0 - highOrderTermRelaxation)*relaxedFlux
              + highOrderTermRelaxation*heDeferredFlux;

            if (reportHighOrderTermRelaxation)
            {
                const scalar maxRaw = max(mag(heDeferredFlux)).value();
                const scalar maxLag =
                    max(mag(relaxedFlux - heDeferredFlux)).value();
                Info<< "Enthalpy HOTR: max raw flux = " << maxRaw
                    << ", relative lag = "
                    << maxLag/(maxRaw + VSMALL) << endl;
            }

            heDeferredFlux = relaxedFlux;
        }
        tHeConvection =
            upwindScalarConvection->fvmDiv(phi, he);
    }
    else
    {
        tHeConvection = mvConvection->fvmDiv(phi, he);
        if (boundedScalarConvection)
        {
            tHeConvection.ref() -=
                fvm::Sp(fvc::surfaceIntegrate(phi), he);
        }
    }

    fvScalarMatrix EEqn
    (
         tHeConvection
      + fvc::div(heDeferredFlux)
      + fvc::div(phi, mechanicalEnergy)
      - fvm::laplacian(energyDiffusivity, he)
     ==
          tEnergySource
        + hDiffCorrSource
        + fvOptions(rho, he)
    );

    audit.captureEnergy(EEqn);
    EEqn.relax();
    fvOptions.constrain(EEqn);

    EEqn.solve(he.name());
    fvOptions.correct(he);
}
