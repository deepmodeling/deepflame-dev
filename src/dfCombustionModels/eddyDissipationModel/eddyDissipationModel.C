/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | Copyright (C) 2011-2015 OpenFOAM Foundation
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "eddyDissipationModel.H"
#include "turbulenceModel.H"
#include "turbulentFluidThermoModel.H"
#include "volFields.H"

namespace Foam
{
namespace combustionModels
{

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

template<class ReactionThermo>
eddyDissipationModel<ReactionThermo>::eddyDissipationModel
(
    const word& modelType,
    ReactionThermo& thermo,
    const compressibleTurbulenceModel& turb,
    const word& combustionProperties
)
:
    singleStepCombustion<ReactionThermo>
    (
        modelType,
        thermo,
        turb,
        combustionProperties
    ),
    C_(readScalar(this->coeffs().lookup("C_EDC"))),
    Cd_(readScalar(this->coeffs().lookup("C_Diff"))),
    Cstiff_(readScalar(this->coeffs().lookup("C_Stiff"))),
    PV_
    (
        IOobject
        (
            "PV",
            this->mesh().time().timeName(),
            this->mesh(),
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        this->mesh(),
        dimensionedScalar("zero",dimless,1.0)
    ),
    mixingRate_(this->mesh().nCells(), 0)
{
    Info<< "EDM semi-implicit common mixing rate: " << this->semiImplicit_ << endl;
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

template<class ReactionThermo>
eddyDissipationModel<ReactionThermo>::~eddyDissipationModel()
{}


// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * * //

template<class ReactionThermo>
Foam::tmp<Foam::volScalarField>
eddyDissipationModel<ReactionThermo>::rtTurb() const
{
    return C_*this->turbulence().epsilon()/
              max(this->turbulence().k(),
              dimensionedScalar("SMALL",dimVelocity*dimVelocity,SMALL));
}

template<class ReactionThermo>
Foam::tmp<Foam::volScalarField>
eddyDissipationModel<ReactionThermo>::rtDiff() const
{
    const CanteraMixture& mixture_ = dynamic_cast<const CanteraMixture&>(this->thermo());
    const volScalarField& YO2 = mixture_.Y("O2");
    const compressible::LESModel& lesModel =
        YO2.db().lookupObject<compressible::LESModel>
        (
         turbulenceModel::propertiesName
        );

    return Cd_*this->thermo().alpha()/this->rho()/sqr(lesModel.delta());
}

template<class ReactionThermo>
void eddyDissipationModel<ReactionThermo>::correct()
{
    //- Set the product volume field, needed by alphat BC
    calcPV();

    if (this->semiImplicit_)
    {
        const auto tk = this->turbulence().k();
        const auto teps = this->turbulence().epsilon();
        const auto trho = this->rho();
        forAll(mixingRate_, c)
        {
            if (!(tk()[c] > 0 && teps()[c] > 0 && trho()[c] > 0))
            {
                FatalErrorInFunction << "Invalid EDM mixing state in cell " << c
                    << abort(FatalError);
            }
            mixingRate_[c] = 0;
        }
    }

    this->wFuel_ ==
        dimensionedScalar("zero", dimMass/pow3(dimLength)/dimTime, 0.0);

    // if (this->active())
    {
        CanteraMixture& mixture_ = dynamic_cast<CanteraMixture&>(this->thermo());

        const label fuelI = this->singleMixture_.fuelIndex();

        const volScalarField& YFuel = mixture_.Y(fuelI);

        const dimensionedScalar s = this->singleMixture_.s();

        if (mixture_.species().contains("O2"))
        {
            const volScalarField& YO2 = mixture_.Y("O2");

            volScalarField rt(rtTurb());
            if (this->mesh().objectRegistry::foundObject<compressible::LESModel>
                (turbulenceModel::propertiesName))
            {
                rt = max(rt, rtDiff());
            }

            // Steady mixing-controlled EDM. rtTurb() includes C_EDC.
            this->wFuel_ ==
                this->rho()*min(YFuel, YO2/s.value())*rt;

            if (this->semiImplicit_)
            {
                // Use exactly the frequency selected for wFuel_, including
                // the diffusion branch when this is an LES calculation.
                const auto trho = this->rho();
                const auto& V = this->mesh().V();
                forAll(mixingRate_, c)
                {
                    mixingRate_[c] = V[c]*trho()[c]*rt[c];
                }
            }

            // Monitor the raw source before semi-implicit species splitting.
            scalar fuelRate = 0;
            const scalarField& volumes = this->mesh().V();
            forAll(volumes, celli)
            {
                fuelRate += volumes[celli]*this->wFuel_[celli];
            }
            reduce(fuelRate, sumOp<scalar>());
            Info<< "EDM_MIXING time=" << this->mesh().time().timeName()
                << " C_EDC=" << C_ << " rawFuelKgPerSec=" << fuelRate << endl;
        }
    }
}


template<class ReactionThermo>
tmp<fvScalarMatrix> eddyDissipationModel<ReactionThermo>::R
(
    volScalarField& Y
) const
{
    if (!this->semiImplicit_)
    {
        return singleStepCombustion<ReactionThermo>::R(Y);
    }

    // EDM relaxes each participating species toward the composition
    // after complete reaction of the limiting reactant. With the extent
    // frozen by correct(), Ytarget_i = Yold_i + nu_i*min(Yfuel,YO2/s).
    // Use the same physical mixing frequency for every participant.
    // At assembly the signed source is exactly nu_i*wFuel_, including
    // trace concentrations. There is no division by a species gap.
    tmp<fvScalarMatrix> tRate(new fvScalarMatrix(Y, dimMass/dimTime));
    const label i = this->singleMixture_.species()[Y.member()];
    const scalar nu = this->singleMixture_.specieStoichCoeffs()[i];
    if (nu == 0) return tRate;

    fvScalarMatrix& rate = tRate.ref();
    scalarField& diag = rate.diag();
    scalarField& source = rate.source();
    const auto& V = this->mesh().V();
    forAll(diag, c)
    {
        // The right-hand-side matrix acts as diag*Y - source.
        diag[c] = -mixingRate_[c];
        source[c] = diag[c]*Y[c] - V[c]*nu*this->wFuel_[c];
    }
    return tRate;
}


template<class ReactionThermo>
bool eddyDissipationModel<ReactionThermo>::read()
{
    if (singleStepCombustion<ReactionThermo>::read())
    {
        this->coeffs().lookup("C") >> C_ ;
        return true;
    }
    else
    {
        return false;
    }
}

template<class ReactionThermo>
label eddyDissipationModel<ReactionThermo>::getParameter() const
{
    return 123;
}

template<class ReactionThermo>
void eddyDissipationModel<ReactionThermo>::calcPV()
{
    CanteraMixture& mixture_ = dynamic_cast<CanteraMixture&>(this->thermo());
    //- Get species mass fraction
    const label fuelI = this->singleMixture_.fuelIndex();
    const volScalarField& YFuel = mixture_.Y(fuelI);
    const volScalarField& YO2 = mixture_.Y("O2");
    const volScalarField& YCO2 = mixture_.Y("CO2");

    const dimensionedScalar s = this->singleMixture_.s();

    //- Get Mspecies/Mfuel from reaction equation
    scalar rCO2(this->singleMixture_.specieStoichCoeffs()
            [mixture_.species()["CO2"]]);
    scalar rH2O(this->singleMixture_.specieStoichCoeffs()
            [mixture_.species()["H2O"]]);

    PV_ = (YCO2*(1.0+rH2O/rCO2)+SMALL)/(YCO2*(1.0+rH2O/rCO2)+SMALL + min(YFuel,YO2/s.value())*(1.0+s.value()));

    return;
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace combustionModels
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
