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
    df = df[df["device_time"] >= 0]

    return df

def save_plot(df, title, file_name):
    for time_column in ["overall_time", "device_time"]:
        plt.figure(figsize=(12, 8))
        sns.lineplot(data=df, x="size", y=time_column, hue="mode", palette="tab20")

        plt.xscale('log', base=2)
        plt.xlabel('Size (ints)', fontsize=14)
        plt.ylabel(f"{make_title(time_column)} (s)", fontsize=14)
        plt.title(f"{make_title(time_column)} vs Size {title}", fontsize=16)

        plt.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1, 1))
        plt.grid(True, which="both", linestyle='--', linewidth=0.5)
        plt.tight_layout()

        #plt.show()
        plt.savefig(f"plots/{file_name}_{time_column}_plot.png", bbox_inches='tight')

if __name__ == "__main__":
    df = read_stats("2024-12-12_12-53-11_timestamp.json", exclude_modes=["odd_even_sort_entire"])

    save_plot(
        df=df,
        title='(Exclude "odd_even_sort_entire")',
        file_name='pow10-15'
    )