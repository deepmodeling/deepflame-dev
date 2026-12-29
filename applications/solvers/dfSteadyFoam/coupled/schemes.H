namespace
{

bool divSchemeStartsWith
(
    const fvMesh& mesh,
    const word& name,
    const word& firstWord
)
{
    ITstream& schemeData = mesh.divScheme(name);
    const bool matches =
        schemeData.size()
     && schemeData[0].isWord()
     && schemeData[0].wordToken() == firstWord;
    schemeData.rewind();
    return matches;
}


bool isLegacyBoundedGaussUpwind
(
    const fvMesh& mesh,
    const word& name
)
{
    ITstream& schemeData = mesh.divScheme(name);
    const bool matches =
        schemeData.size() == 3
     && schemeData[0].isWord()
     && schemeData[0].wordToken() == "bounded"
     && schemeData[1].isWord()
     && schemeData[1].wordToken() == "Gauss"
     && schemeData[2].isWord()
     && schemeData[2].wordToken() == "upwind";
    schemeData.rewind();
    return matches;
}


bool isGaussLinearGradient(const fvMesh& mesh, const word& name)
{
    ITstream& schemeData = mesh.gradScheme(name);
    const bool matches =
        schemeData.size() == 2
     && schemeData[0].isWord()
     && schemeData[0].wordToken() == "Gauss"
     && schemeData[1].isWord()
     && schemeData[1].wordToken() == "linear";
    schemeData.rewind();
    return matches;
}


bool isLinearInterpolation(const fvMesh& mesh, const word& name)
{
    ITstream& schemeData = mesh.interpolationScheme(name);
    const bool matches =
        schemeData.size() == 1
     && schemeData[0].isWord()
     && schemeData[0].wordToken() == "linear";
    schemeData.rewind();
    return matches;
}


bool isCorrectedSnGrad(const fvMesh& mesh, const word& name)
{
    ITstream& schemeData = mesh.snGradScheme(name);
    const bool matches =
        schemeData.size() == 1
     && schemeData[0].isWord()
     && schemeData[0].wordToken() == "corrected";
    schemeData.rewind();
    return matches;
}

}
