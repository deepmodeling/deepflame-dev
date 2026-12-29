/*---------------------------------------------------------------------------*\
  Steady compressible mass-continuity diagnostics.

  phi is a mass flux, so report integrated errors in kg/s and normalize the
  local absolute imbalance by the mean physical-boundary throughput.  The
  standard incompressible/continuityErrs.H multiplies div(phi) by deltaT and
  labels the result as a time-step error, which is not useful for this steady
  solver.
\*---------------------------------------------------------------------------*/

{
    const volScalarField massContErr(fvc::div(phi));

    const scalar localMassImbalance =
        fvc::domainIntegrate(mag(massContErr)).value();
    const scalar netMassImbalance =
        fvc::domainIntegrate(massContErr).value();

    scalar boundaryAbsMassFlow = 0.0;
    forAll(phi.boundaryField(), patchi)
    {
        if (!mesh.boundary()[patchi].coupled())
        {
            boundaryAbsMassFlow +=
                sum(mag(phi.boundaryField()[patchi]));
        }
    }
    reduce(boundaryAbsMassFlow, sumOp<scalar>());

    // For a balanced open domain, sum(|boundary phi|) counts the same mass
    // once at inlets and once at outlets.
    const scalar massFlowScale = 0.5*boundaryAbsMassFlow;
    const scalar relativeLocalImbalance =
        localMassImbalance/(massFlowScale + VSMALL);
    const scalar relativeNetImbalance =
        netMassImbalance/(massFlowScale + VSMALL);

    Info<< "steady mass continuity: relative local = "
        << relativeLocalImbalance << ", relative net = "
        << relativeNetImbalance << endl;
}

// ************************************************************************* //
