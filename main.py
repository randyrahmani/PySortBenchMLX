import mlx.core as mx
import time

def run_gpu_sort_for_duration(duration_seconds=300, array_size=20_000_000):
    if not mx.metal.is_available():
        print("Metal GPU is not available on this machine.")
        return

    print("--------------------------------------------")
    print(f"Starting GPU sort loop for {duration_seconds // 60} minutes ({duration_seconds}s)...")
    print(f"Sorting {array_size:,} float32 elements per iteration.")
    print("--------------------------------------------\n")

    start_time = time.time()
    end_time = start_time + duration_seconds
    iterations = 0
    last_print_time = start_time

    while time.time() < end_time:
        # Generate random numbers on the GPU and sort them
        arr = mx.random.uniform(shape=(array_size,))
        sorted_arr = mx.sort(arr)
        
        # Force MLX to execute the GPU computation immediately
        mx.eval(sorted_arr)
        iterations += 1

        # Print a progress update every 30 seconds
        now = time.time()
        if now - last_print_time >= 30:
            elapsed = now - start_time
            remaining = max(0, end_time - now)
            print(f"Elapsed: {elapsed:.0f}s | Remaining: {remaining:.0f}s | Sorts completed: {iterations:,}")
            last_print_time = now

    total_time = time.time() - start_time
    print(f"\nDone! Completed {iterations:,} GPU sorts in {total_time:.2f} seconds.")

if __name__ == "__main__":
    run_gpu_sort_for_duration(duration_seconds=300)