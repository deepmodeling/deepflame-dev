#ifndef dfSteadySpeciesEnthalpy_H
#define dfSteadySpeciesEnthalpy_H

namespace Foam
{
// The COUPLED branch always selects ha. Older chemistry models name
// this field hai, while newer versions expose the selected energy as hei.
template<class Chemistry>
auto absoluteSpeciesEnthalpy(Chemistry& chemistry, label i, int)
    -> decltype(chemistry.hai(i))
{
    return chemistry.hai(i);
}

template<class Chemistry>
auto absoluteSpeciesEnthalpy(Chemistry& chemistry, label i, long)
    -> decltype(chemistry.hei(i))
{
    return chemistry.hei(i);
}
}
#endif
