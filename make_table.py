# Had AI generate a script to turn the classification reports into jpg tables

import matplotlib.pyplot as plt


def make_table(data, filename):
    col_labels = ["Class", "Precision", "Recall", "F1-Score", "Support"]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axis("off")

    table = ax.table(
        cellText=data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    for col in range(len(col_labels)):
        cell = table[0, col]
        cell.set_facecolor("#4A6B44")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("#CCCCCC")

    for row in range(1, len(data) + 1):
        is_divider = data[row - 1][0] == ""
        is_summary = data[row - 1][0] in ("accuracy", "macro avg", "weighted avg")

        for col in range(len(col_labels)):
            cell = table[row, col]
            cell.set_edgecolor("#CCCCCC")

            if is_divider:
                cell.set_facecolor("#F9F9F9")
                cell.set_edgecolor("#F9F9F9")
            elif is_summary:
                cell.set_facecolor("#EEF3ED")
                cell.set_text_props(fontstyle="italic")
            elif row % 2 == 0:
                cell.set_facecolor("#F5F8F4")
            else:
                cell.set_facecolor("#FFFFFF")

    for row in range(1, len(data) + 1):
        table[row, 0].set_text_props(ha="left")
        table[row, 0]._loc = "left"

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


lr_data = [
    ["angry",        "0.10", "0.02", "0.03", "55"],
    ["calm",         "0.20", "0.08", "0.11", "52"],
    ["happy",        "0.52", "0.79", "0.63", "106"],
    ["sad",          "0.66", "0.75", "0.70", "148"],
    ["", "", "", "", ""],
    ["accuracy",     "",     "",     "0.55", "361"],
    ["macro avg",    "0.37", "0.41", "0.37", "361"],
    ["weighted avg", "0.47", "0.55", "0.49", "361"],
]

cnn_data = [
    ["angry",        "0.00", "0.00", "0.00", "55"],
    ["calm",         "0.40", "0.08", "0.13", "52"],
    ["happy",        "0.49", "0.86", "0.63", "106"],
    ["sad",          "0.71", "0.77", "0.74", "148"],
    ["", "", "", "", ""],
    ["accuracy",     "",     "",     "0.58", "361"],
    ["macro avg",    "0.40", "0.43", "0.37", "361"],
    ["weighted avg", "0.49", "0.58", "0.50", "361"],
]

resnet_data = [
    ["angry",        "0.27", "0.05", "0.09", "55"],
    ["calm",         "0.22", "0.31", "0.26", "52"],
    ["happy",        "0.65", "0.41", "0.50", "106"],
    ["sad",          "0.61", "0.87", "0.72", "148"],
    ["", "", "", "", ""],
    ["accuracy",     "",     "",     "0.53", "361"],
    ["macro avg",    "0.44", "0.41", "0.39", "361"],
    ["weighted avg", "0.52", "0.53", "0.49", "361"],
]

resnet_frozen_data = [
    ["angry",        "0.21", "0.38", "0.27", "55"],
    ["calm",         "0.26", "0.13", "0.18", "52"],
    ["happy",        "0.65", "0.66", "0.65", "106"],
    ["sad",          "0.76", "0.66", "0.71", "148"],
    ["", "", "", "", ""],
    ["accuracy",     "",     "",     "0.54", "361"],
    ["macro avg",    "0.47", "0.46", "0.45", "361"],
    ["weighted avg", "0.57", "0.54", "0.55", "361"],
]

make_table(lr_data,            "table_lr.png")
make_table(cnn_data,           "table_cnn.png")
make_table(resnet_data,        "table_resnet.png")
make_table(resnet_frozen_data, "table_resnet_frozen.png")
