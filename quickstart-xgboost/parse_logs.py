import re
import pandas as pd

def parse_and_save_logs(filename):
    data = []
    
    # 1. Read the file to extract metrics
    # Regex handles ANSI colors and extracts Client ID, Round, Type, MAE, n
    pattern = re.compile(r"\[Client (\d+)\].*Round (\d+) \| (Train|Val) MAE = ([\d.]+) \| n = (\d+)")

    try:
        with open(filename, "r") as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    data.append({
                        "Round": int(match.group(2)),
                        "Client": int(match.group(1)),
                        "Type": match.group(3),
                        "MAE": float(match.group(4)),
                        "Samples": int(match.group(5))
                    })
    except FileNotFoundError:
        print(f"Error: Could not find file '{filename}'")
        return

    if not data:
        print("No metrics found in the log file.")
        return

    # 2. Calculate Weighted Averages (Global MAE)
    df = pd.DataFrame(data)

    def weighted_avg(x):
        return (x["MAE"] * x["Samples"]).sum() / x["Samples"].sum()

    global_metrics = df.groupby(["Round", "Type"]).apply(weighted_avg).reset_index(name="Global_MAE")
    pivot_table = global_metrics.pivot(index="Round", columns="Type", values="Global_MAE")

    # 3. Format the Output string
    output_string = "\n" + "="*40 + "\n"
    output_string += "   GLOBAL MODEL PERFORMANCE SUMMARY\n"
    output_string += "="*40 + "\n"
    output_string += pivot_table.to_string() + "\n"
    output_string += "="*40 + "\n"

    # 4. Append the summary to the SAME file (whole1.txt)
    with open(filename, "a") as f:
        f.write(output_string)

    # 5. Also print to console so you know it finished
    print(f"Success! Summary appended to {filename}")
    print(output_string)

if __name__ == "__main__":
    parse_and_save_logs("wheat_cyclic123456.txt")
