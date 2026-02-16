{
  description = "JAX CUDA via pip/uv inside Nix shell";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
        cuda = pkgs.cudaPackages_12;
      in {
        devShells.default = pkgs.mkShell {

          packages = [
            pkgs.python313
            pkgs.uv
            cuda.cudatoolkit
            cuda.cudnn
          ];

          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
            cuda.cudatoolkit
            cuda.cudnn
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ] + ":/run/opengl-driver/lib";

          shellHook = ''

            export UV_LINK_MODE=copy
            export XLA_PYTHON_CLIENT_PREALLOCATE=false

            source .venv/bin/activate
            
            echo "------------------------------"
            echo "Entered Nix dev shell for system: ${system}"
            echo "Python path: $(which python)"
            echo "GLIBC version: $(ldd --version | head -n1)"
            echo "CUDA version: $(nvcc --version | grep release)"
            echo "JAX devices: $(python -c 'import jax; print(jax.devices())')"
            echo " ------------------------------"
          '';
        };
      });
}
