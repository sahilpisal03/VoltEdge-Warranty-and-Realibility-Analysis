regions = failures.groupby(failures["region"])["product_id"].count()
# sold_products = sales["quantity_sold"].sum()

# failure_rate = (regions / sold_products).sort_values(ascending=False)

# plt.figure(figsize=(10, 4))

# plt.bar(
#     regions.index.astype(str),
#     failure_rate.values,
#     color="steelblue"
# )

# plt.title("Failure Rate by Region")
# plt.xlabel("Region")
# plt.ylabel("Failure Rate")
# plt.xticks(rotation=45, ha="right")
# plt.tight_layout()

# plt.savefig(
#     PLOT_DIR / "failure_rate_region.png",
#     dpi=300,
#     bbox_inches="tight"
# )

# plt.show()