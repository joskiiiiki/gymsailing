{
  lib,
  buildPythonPackage,
  hatchling,
  gymnasium,
  pygame,
  numpy,
  scipy,
}:

buildPythonPackage {
  pname = "gym-sailing";
  version = "0.2.1";
  pyproject = true;

  # Only the actual package sources; drop the vendored gymnasium/ copy,
  # editor metadata, and bytecode caches that live alongside it.
  src = lib.cleanSourceWith {
    src = ./.;
    filter =
      path: type:
      let
        base = baseNameOf path;
      in
      !(lib.elem base [
        ".idea"
        "__pycache__"
        "gymnasium"
      ]);
  };

  build-system = [ hatchling ];

  dependencies = [
    gymnasium
    scipy
    pygame
    numpy
  ];

  pythonImportsCheck = [ "gym_sailing" ];

  meta = {
    description = "Sailing environment for OpenAI Gym / Gymnasium (local fork)";
    homepage = "https://github.com/Gabo-Tor/gym-sailing";
    license = lib.licenses.mit;
  };
}
