#ifndef speciesNormalisation_H
#define speciesNormalisation_H

#include "fvCFD.H"

namespace Foam
{
// Validate every rank before committing the normalized composition.
void normaliseSpecies(PtrList<volScalarField>& Y);
}

#endif
