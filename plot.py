import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DUMMY_FUNCTIONS = {
    "odd_even_sort_entire": 2**20, 
    "chunked_bitonic_sort_chunked_tiled_merge": 2**26, 
    "shared_chunked_bitonic_sort_chunked_tiled_merge": 2**26
}
def make_title(s):
    return s.replace('_', ' ').title()

def read_stats(file_name, include_modes=[], exclude_modes=[]):
    with open(f"stats/{file_name}", 'r') as file:
        data = json.load(file)

    df = pd.DataFrame({
        "mode": data["mode"],
        "size": [2**p for p in data["power"]],
        "overall_time": data["overall_time"],
        "device_time": data["device_time"]
    })
    # only include specified modes
    if include_modes:
        df = df[df["mode"].isin(include_modes)]
    # exclude specified modes
    df = df[~df["mode"].isin(exclude_modes)]
    # remove dummy data
    for key, value in DUMMY_FUNCTIONS.items():
        df = df[~((df["mode"] == key) & (df["size"] > value))]
    # melt df to have a single time column
    df = pd.melt(df, id_vars=["mode", "size"], value_vars=["overall_time", "device_time"], var_name="time_type", value_name="time")
    # remove negative times (only sequential mode has negative times)
    df = df[df["time"] >= 0]

    return df

def save_plot(df, title, file_name):
    for time_type in df["time_type"].unique():
        filt_df = df[df["time_type"] == time_type]
        palette = "tab20" if len(filt_df["mode"].unique()) > 10 else "tab10"
        plt.figure(figsize=(12, 8))
        sns.lineplot(data=filt_df, x="size", y="time", hue="mode", palette=palette)

        plt.xscale('log', base=2)
        plt.xlabel('Array Size', fontsize=14)
        plt.ylabel(f"{make_title(time_type)} (s)", fontsize=14)
        plt.title(f"{make_title(time_type)} vs Array Size {title}", fontsize=16)

        plt.legend(fontsize=15)
        plt.grid(True, which="both", linestyle='--', linewidth=0.5)
        plt.tight_layout()

        #plt.show()
        plt.savefig(f"plots/{file_name}_{time_type}_plot.png", bbox_inches='tight')

if __name__ == "__main__":
    modes = [
        "sequential", 
        "odd_even_sort_entire", 
        "chunked_odd_even_sort_naive_merge", 
        "shared_chunked_odd_even_sort_naive_merge", 
        "bitonic_sort_entire", 
        "chunked_bitonic_sort_naive_merge", 
        "chunked_bitonic_sort_chunked_merge", 
        "shared_bitonic_sort_naive_merge", 
        "shared_chunked_bitonic_sort_chunked_merge", 
        "chunked_bitonic_sort_naive_tiled_merge", 
        "chunked_bitonic_sort_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_chunked_tiled_merge",
        "chunked_bitonic_sort_flattened_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge",
    ]
    odd_even_modes = [
        "sequential", 
        "chunked_odd_even_sort_naive_merge", 
        "shared_chunked_odd_even_sort_naive_merge", 
    ]
    bitonic_global_modes = [
        "sequential", 
        "bitonic_sort_entire", 
        "chunked_bitonic_sort_naive_merge", 
        "chunked_bitonic_sort_chunked_merge", 
        "chunked_bitonic_sort_tiled_merge", 
        "chunked_bitonic_sort_chunked_tiled_merge",
        "chunked_bitonic_sort_flattened_chunked_tiled_merge",
    ]
    bitonic_shared_modes = [
        "sequential", 
        "shared_chunked_odd_even_sort_naive_merge", 
        "bitonic_sort_entire", 
        "shared_bitonic_sort_naive_merge", 
        "shared_chunked_bitonic_sort_chunked_merge", 
        "shared_chunked_bitonic_sort_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge",
    ]
    combined = [
        "sequential", 
        "bitonic_sort_entire",
        "shared_bitonic_sort_naive_merge", 
        "shared_chunked_bitonic_sort_chunked_merge", 
        "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge",
    ]
    tiling_modes = [
        "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_1024_tile_size",
        "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_2048_tile_size",
        "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_4096_tile_size",
        "shared_chunked_bitonic_sort_flattened_chunked_sattic_tiled_merge_6144_tile_size",
    ]

    df = read_stats("all_stats_2.json", include_modes=combined)
    save_plot(
        df=df,
        title=': Fastest Odd-Even vs. Select Bitonic Sorts',
        file_name='combined'
    )
    df = read_stats("2024-12-12_12-53-11_timestamp.json", include_modes=bitonic_global_modes)
    save_plot(
        df=df,
        title='Bitonic Global Sort',
        file_name='pow10-15_bitonic_global'
    )
    df = read_stats("2024-12-12_12-53-11_timestamp.json", include_modes=bitonic_shared_modes)
    save_plot(
        df=df,
        title='Bitonic Shared Sort',
        file_name='pow10-15_bitonic_shared'
    )