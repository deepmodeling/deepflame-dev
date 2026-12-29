{
    // OpenFOAM 7 registers bounded Gauss upwind as a scalar scheme.
    // Preserve the multivariate path for the standard SIMPLE schemes.
    tmp<fv::convectionScheme<scalar>> mvConvection;
    if (isLegacyBoundedGaussUpwind(mesh, "div(phi,Yi_h)"))
    {
        mvConvection = fv::convectionScheme<scalar>::New
        (
            mesh, phi, mesh.divScheme("div(phi,Yi_h)")
        );
    }
    else
    {
        mvConvection = fv::convectionScheme<scalar>::New
        (
            mesh, fields, phi, mesh.divScheme("div(phi,Yi_h)")
        );
    }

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
            
            fvScalarMatrix YiEqn
            (
                mvConvection->fvmDiv(phi, Yi)
              - fvm::laplacian(turbulence->muEff(), Yi)
             ==
                combustion->R(Yi)
              + fvOptions(rho, Yi)
            );

            YiEqn.relax();

            fvOptions.constrain(YiEqn);

            YiEqn.solve("Yi");

            fvOptions.correct(Yi);

            Yi.max(0.0);
            Yt += Yi;
        }
    }

    Y[inertIndex] = scalar(1) - Yt;
    Y[inertIndex].max(0.0);
}
