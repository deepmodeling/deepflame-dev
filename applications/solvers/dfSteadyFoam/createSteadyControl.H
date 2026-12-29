// Choose once before fields are created. OpenFOAM reads the selected
// dictionary again during simple.loop(), including its residual controls.
const dictionary& solutionSettings = mesh.solutionDict();
const word steadyAlgorithm
(
    solutionSettings.lookupOrDefault<word>("algorithm", "SIMPLE")
);
if (steadyAlgorithm != "SIMPLE" && steadyAlgorithm != "COUPLED")
{
    FatalIOErrorInFunction(solutionSettings)
        << "Unknown steady algorithm '" << steadyAlgorithm
        << "'. Expected SIMPLE or COUPLED." << exit(FatalIOError);
}

const bool useCoupled = steadyAlgorithm == "COUPLED";
// Existing compact cases store coupled controls in SIMPLE.
const word controlName
(
    useCoupled && !solutionSettings.found("COUPLED") ? word("SIMPLE")
                                                   : steadyAlgorithm
);
if (!solutionSettings.isDict(controlName))
{
    FatalIOErrorInFunction(solutionSettings)
        << "Missing or invalid " << controlName
        << " dictionary for algorithm " << steadyAlgorithm
        << exit(FatalIOError);
}
Info<< "Steady algorithm = " << steadyAlgorithm
    << " (fvSolution controls = " << controlName << ')' << endl;
simpleControl simple(mesh, controlName);
