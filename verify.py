import mlx.core as mx

print(f"MLX version: {mx.__version__}")
print(f"Metal available: {mx.metal.is_available()}")