import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def make_title(s):
    return s.replace('_', ' ').title()

def read_stats(file_name, exclude_modes=[]):
    with open(f"stats/{file_name}", 'r') as file:
        data = json.load(file)

    df = pd.DataFrame({
        "mode": data["mode"],
        "size": [2**p for p in data["power"]],
        "overall_time": data["overall_time"],
        "device_time": data["device_time"]
    })
    df = df[~df["mode"].isin(exclude_modes)]
    df = pd.melt(df, id_vars=["mode", "size"], value_vars=["overall_time", "device_time"], var_name="time_type", value_name="time")
    df = df[df["time"] >= 0]

    return df

def save_plot(df, title, file_name):
    for time_type in df["time_type"].unique():
        plt.figure(figsize=(12, 8))
        sns.lineplot(data=df[df["time_type"] == time_type], x="size", y="time", hue="mode", palette="tab20")

        plt.xscale('log', base=2)
        plt.xlabel('Size (ints)', fontsize=14)
        plt.ylabel(f"{make_title(time_type)} (s)", fontsize=14)
        plt.title(f"{make_title(time_type)} vs Size {title}", fontsize=16)

        plt.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1, 1))
        plt.grid(True, which="both", linestyle='--', linewidth=0.5)
        plt.tight_layout()

        #plt.show()
        plt.savefig(f"plots/{file_name}_{time_type}_plot.png", bbox_inches='tight')

if __name__ == "__main__":
    df = read_stats("2024-12-12_20-24-36_timestamp.json", exclude_modes=["odd_even_sort_entire", "shared_chunked_bitonic_sort_chunked_tiled_merge", "chunked_bitonic_sort_chunked_tiled_merge"])

    save_plot(
        df=df,
        title='(Everything with 2^28)',
        file_name='28_power'
    )