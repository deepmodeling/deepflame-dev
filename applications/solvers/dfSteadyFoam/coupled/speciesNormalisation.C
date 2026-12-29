#include "speciesNormalisation.H"
#include <cmath>

namespace Foam
{

void normaliseSpecies(PtrList<volScalarField>& Y)
{
    // Save one denominator per cell. Leave fields untouched if any rank
    // has an invalid composition, including a zero or non-finite sum.
    scalarField sums(Y.empty() ? 0 : Y[0].size(), 0);
    label bad = Y.empty();
    forAll(Y, i)
    {
        forAll(sums, celli)
        {
            const scalar y = Y[i][celli];
            if (!std::isfinite(y) || y < 0) bad = 1;
            else sums[celli] += y;
        }
    }
    forAll(sums, celli)
    {
        if (!std::isfinite(sums[celli]) || sums[celli] <= 0) bad = 1;
    }
    reduce(bad, sumOp<label>());
    if (bad)
    {
        FatalErrorInFunction
            << "Cannot normalize raw species: negative/non-finite species, "
            << "zero or non-finite sum on " << bad << " rank(s). "
            << "No normalized fields committed; no clipping was attempted."
            << exit(FatalError);
    }

    forAll(Y, i)
    {
        scalarField& values = Y[i].primitiveFieldRef();
        forAll(values, celli)
        {
            if (sums[celli] != 1) values[celli] /= sums[celli];
        }
        Y[i].correctBoundaryConditions();
    }
}

}
