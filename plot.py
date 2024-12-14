import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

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
    if include_modes:
        df = df[df["mode"].isin(include_modes)]
    df = df[~df["mode"].isin(exclude_modes)]
    df = pd.melt(df, id_vars=["mode", "size"], value_vars=["overall_time", "device_time"], var_name="time_type", value_name="time")
    df = df[df["time"] >= 0]

    return df

def save_plot(df, title, file_name):
    for time_type in df["time_type"].unique():
        #for sort_base in ["odd_even_sort", "bitonic_sort"]:
        #for mem_type in ["chunked", "shared", "entire"]:
        #filt_df = df[((df["mode"].str.contains(sort_base)) | (df["mode"] == 'sequential')) & (df["time_type"] == time_type)]
        filt_df = df[df["time_type"] == time_type]
        palette = "tab20" if len(filt_df["mode"].unique()) > 10 else "tab10"
        plt.figure(figsize=(12, 8))
        sns.lineplot(data=filt_df, x="size", y="time", hue="mode", palette=palette)

        plt.xscale('log', base=2)
        plt.xlabel('Size (ints)', fontsize=14)
        plt.ylabel(f"{make_title(time_type)} (s)", fontsize=14)
        plt.title(f"{make_title(time_type)} vs Size {title}", fontsize=16)

        #plt.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1, 1))
        plt.legend(fontsize=10)
        plt.grid(True, which="both", linestyle='--', linewidth=0.5)
        plt.tight_layout()

        #plt.show()
        plt.savefig(f"plots/{file_name}_{time_type}_plot.png", bbox_inches='tight')

if __name__ == "__main__":
    modes = [
        "sequential", 
        "odd_even_sort_entire", 
        "chunked_odd_even_sort_with_naive_parallel_merge", 
        "shared_chunked_odd_even_sort_with_naive_parallel_merge", 
        "bitonic_sort_entire", 
        "chunked_bitonic_sort_naive_merge", 
        "chunked_bitonic_sort_chunked_merge", 
        "shared_bitonic_sort_naive_parallel_merge", 
        "shared_chunked_bitonic_sort_chunked_merge", 
        "chunked_bitonic_sort_tiled_merge", 
        "chunked_bitonic_sort_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_chunked_tiled_merge",
        "chunked_bitonic_sort_flattened_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge",
    ]
    odd_even_modes = [
        "sequential", 
        "chunked_odd_even_sort_with_naive_parallel_merge", 
        "shared_chunked_odd_even_sort_with_naive_parallel_merge", 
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
        "shared_bitonic_sort_naive_parallel_merge", 
        "shared_chunked_bitonic_sort_chunked_merge", 
        "shared_chunked_bitonic_sort_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge",
    ]

    df = read_stats("2024-12-12_12-53-11_timestamp.json", include_modes=odd_even_modes)
    save_plot(
        df=df,
        title='Odd Even Sort',
        file_name='pow10-15_odd_even'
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