{
  pkgs ? import <nixpkgs> { },
}:

let
  # Patch array-api-compat at the package-set level so the fix propagates
  # to everything that depends on it (e.g. gymnasium), not just a local binding.
  python = pkgs.python313.override {
    packageOverrides = self: super: {
      array-api-compat = super.array-api-compat.overridePythonAttrs (old: {
        # nixpkgs' array-api-compat test suite is pinned to api_version=2024.12,
        # but the jax version in nixpkgs-unstable only supports 2025.12 —
        # two upstream tests fail as a result and break the build. Skip checks.
        doCheck = false;
      });
    };
  };

  pythonPackages = python.pkgs;

  # Override pygame-ce to disable failing tests (same as your working flake)
  pygame-ce = pythonPackages.pygame-ce.overridePythonAttrs (old: {
    doCheck = false;
    checkPhase = ''
      runHook preCheck
      ${pythonPackages.python.interpreter} -m pygame.tests -v --exclude opengl,timing,pixelarray_test,surface_test,window_test--time_out 300
      runHook postCheck
    '';
    installCheckPhase = ''
      runHook preCheck
      runHook postCheck
    '';
    propagatedBuildInputs = (old.propagatedBuildInputs or [ ]) ++ [
      pythonPackages.numpy
    ];
  });
  gym-sailing = pythonPackages.callPackage ./GYM-SAILING { };
in
pkgs.mkShell {
  packages = [
    gym-sailing
    python
    pygame-ce
    pythonPackages.gymnasium
    pythonPackages.stable-baselines3
    pythonPackages.numpy
    pythonPackages.pip
    pythonPackages.setuptools
    pythonPackages.platformdirs
    pythonPackages.dill
    pythonPackages.matplotlib
    pythonPackages.pytest
    pkgs.uv
    pkgs.ruff
    pkgs.pyright
  ];

  shellHook = ''
    echo "gymsailing dev environment loaded"
    echo "Python version: $(python --version)"
    echo "Pygame version: $(python -c 'import pygame; print(pygame.version.ver)')"
    echo ""
    echo "Available packages:"
    echo "  - pygame-ce"
    echo "  - pygame_gui"
    echo "  - gymnasium"
    echo "  - numpy"
    echo "  - matplotlib"
    echo ""
    echo "gym_sailing is not in nixpkgs — install it into this shell with:"
    echo "  uv pip install --no-deps gym_sailing"
  '';

  # Required for pygame display backends (X11 + Wayland/XWayland)
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.libGL
    pkgs.libGLU
    pkgs.xorg.libX11
    pkgs.xorg.libXext
    pkgs.xorg.libXrandr
    pkgs.xorg.libXi
    pkgs.xorg.libXcursor
    pkgs.wayland
    pkgs.libxkbcommon
    pkgs.libdecor
  ];
}
