#ifndef massFlowInlets_H
#define massFlowInlets_H

#include "fvCFD.H"
#include "IStringStream.H"
#include "OStringStream.H"

namespace Foam
{

// Match the precedence in OpenFOAM 7 flowRateInletVelocity::updateCoeffs.
// Only a rate tied to the evolving solver density has a fixed total mass flux.
inline bool usesSolverMassFlow(const dictionary& bc, const word& densityName)
{
    if (bc.found("volumetricFlowRate") || !bc.found("massFlowRate"))
    {
        return false;
    }
    const word name = bc.lookupOrDefault<word>("rho", "rho");
    return name != "none" && name == densityName;
}

// The patch class keeps its rate mode private. Inspect the resolved form once,
// including on ranks with zero local faces. No time-directory files are read.
inline boolList massFlowInlets(const volVectorField& U, const volScalarField& rho)
{
    const auto& boundary = U.boundaryField();
    boolList selected(boundary.size(), false);
    forAll(boundary, patchi)
    {
        const auto& patch = boundary[patchi];
        if (patch.type() != "flowRateInletVelocity") continue;

        OStringStream entries;
        patch.write(entries);
        IStringStream input(entries.str());
        const dictionary bc(input);
        selected[patchi] = usesSolverMassFlow(bc, rho.name());
    }
    return selected;
}

}

#endif
