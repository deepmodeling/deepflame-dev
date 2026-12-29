#ifndef aaSpeciesAdmissibility_H
#define aaSpeciesAdmissibility_H
#include <cmath>

// Pure scratch-state validation; no OpenFOAM fields or thermodynamic state.
// A finite positive but unnormalised composition is NOT silently normalised.
namespace aaSafety
{
template<class Field>
bool speciesValid(const Field& state, int cells, int species,
                  double tolerance)
{
    bool valid=true;
    for (int c=0;c<cells;++c)
    {
        double sum=0;
        for (int i=0;i<species;++i)
        {
            const double y=state[(i+1)*cells+c];
            if (!std::isfinite(y) || y<0) valid=false;
            sum+=y;
        }
        const double error=std::abs(sum-1);
        if (!std::isfinite(sum) || error>tolerance) valid=false;
    }
    return valid;
}

template<class Field>
bool prepareSpecies(Field& state, int cells, int species,
                    double tolerance)
{
    if (!speciesValid(state,cells,species,tolerance)) return false;
    // Check every repair before mutating even the scratch state.
    for (int c=0;c<cells;++c)
    {
        double sum=0,largest=0;
        for (int i=0;i<species;++i)
        {
            const double y=state[(i+1)*cells+c];
            sum+=y;
            if (y>largest) largest=y;
        }
        if (largest+(1-sum)<0) return false;
    }
    for (int c=0;c<cells;++c)
    {
        double sum=0;
        int largest=0;
        for (int i=0;i<species;++i)
        {
            sum+=state[(i+1)*cells+c];
            if (state[(i+1)*cells+c]>state[(largest+1)*cells+c]) largest=i;
        }
        state[(largest+1)*cells+c]+=1-sum;
    }
    return true;
}
}
#endif
