{
  pkgs ? import <nixpkgs> { },
}:

let
  # PyPy interpreter (JIT) + its package set. nixpkgs builds numpy/scipy/
  # gymnasium/etc. against pypy3.11, so the same packages are available here.
  python = pkgs.pypy3.override {
    packageOverrides = self: super: {
      # Patch array-api-compat at the package-set level so the fix propagates
      # to everything that depends on it (e.g. gymnasium), not just a local binding.
      array-api-compat = super.array-api-compat.overridePythonAttrs (old: {
        # nixpkgs' array-api-compat test suite is pinned to api_version=2024.12,
        # but the jax version in nixpkgs-unstable only supports 2025.12 —
        # two upstream tests fail as a result and break the build. Skip checks.
        doCheck = false;
      });

      # nixpkgs' gymnasium puts jax/flax/torch/mujoco/opencv/... in its test
      # inputs. None of them build on PyPy, and gymnasium's own test suite is
      # not something we run — stripping them avoids dragging in the whole
      # jax/torch toolchain (which bottoms out at sphinx, Python >= 3.12 only).
      gymnasium = super.gymnasium.overridePythonAttrs (old: {
        doCheck = false;
        nativeBuildInputs = builtins.filter
          (d: !(builtins.elem (d.pname or d.name or "")
            [ "flax" "jax" "jaxlib" "torch" "mujoco" "opencv4" "pybox2d" "moviepy" ]))
          (old.nativeBuildInputs or [ ]);
      });

      # beniget -> pythran -> scipy: beniget's test suite asserts CPython-only
      # type names (`builtin_function_or_method`, which PyPy reports as
      # `builtin_function`), so its checks fail on PyPy. pythran's own tests are
      # similarly PyPy-sensitive. We only need them to build scipy, not to test
      # themselves, so skip their checks.
      beniget = super.beniget.overridePythonAttrs (old: { doCheck = false; });
      pythran = super.pythran.overridePythonAttrs (old: { doCheck = false; });

      # numpy/scipy/matplotlib run their full (huge) test suites as their
      # checkPhase; on PyPy those are slow and flaky, and a dev shell doesn't
      # need them. Skip checks to keep the build tractable.
      numpy = super.numpy.overridePythonAttrs (old: { doCheck = false; });
      scipy = super.scipy.overridePythonAttrs (old: { doCheck = false; });
      matplotlib = super.matplotlib.overridePythonAttrs (old: { doCheck = false; });
    };
  };

  pythonPackages = python.pkgs;

  # `pypy3` ships only `bin/pypy3` (no `bin/python`), so shim `python` so the
  # usual `python main.py` invocation runs under PyPy.
  python-shim = pkgs.writeShellScriptBin "python" ''
    exec ${python}/bin/pypy3 "$@"
  '';

  # Override pygame-ce to disable failing tests (same as your working flake).
  # Also drop sphinx/sphinx-autoapi from its build-system: sphinx 9.x requires
  # Python >= 3.12, so it is unavailable on pypy3.11. pygame-ce only needs it to
  # regenerate API docs during the build, which we don't want (doc generation is
  # `check: false` in its meson.build, so it doesn't need to succeed).
  pygame-ce = pythonPackages.pygame-ce.overridePythonAttrs (old: {
    doCheck = false;
    build-system = builtins.filter
      (d: !(builtins.elem (d.pname or d.name or "") [ "sphinx" "sphinx-autoapi" ]))
      (old.build-system or [ ]);
    nativeBuildInputs = builtins.filter
      (d: !(builtins.elem (d.pname or d.name or "") [ "sphinx" "sphinx-autoapi" ]))
      (old.nativeBuildInputs or [ ]);
    checkPhase = ''
      runHook preCheck
      ${pythonPackages.python.interpreter} -m pygame.tests -v --exclude opengl,timing,pixelarray_test,surface_test,window_test --time_out 300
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
    python-shim
    pygame-ce
    pythonPackages.gymnasium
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
    echo "gymsailing dev environment loaded (PyPy)"
    echo "Python version: $(python --version)"
    echo "Pygame version: $(python -c 'import pygame; print(pygame.version.ver)')"
    echo ""
    echo "Available packages:"
    echo "  - pygame-ce"
    echo "  - gymnasium"
    echo "  - numpy"
    echo "  - matplotlib"
    echo ""
    echo "This shell runs Python under PyPy (JIT). stable-baselines3/torch are"
    echo "not available on PyPy — use a CPython env (main branch) for sb.py."
  '';

  # Required for pygame display backends (X11 + Wayland/XWayland)
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.libGL
    pkgs.libGLU
    pkgs.libx11
    pkgs.libxext
    pkgs.libxrandr
    pkgs.libxi
    pkgs.libxcursor
    pkgs.wayland
    pkgs.libxkbcommon
    pkgs.libdecor
  ];
}
