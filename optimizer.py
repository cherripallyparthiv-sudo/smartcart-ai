import itertools
import pandas as pd


def load_data(csv_path: str = "groceries_30.csv") -> pd.DataFrame:
    """Load the grocery CSV and calculate normalized unit prices (per 100g or 100ml)."""
    df = pd.read_csv(csv_path)
    df = df[df["in_stock"] == True].copy()

    # Calculate price per 100g or 100ml so different pack sizes can be compared fairly
    df["price_per_100_unit"] = (df["price"] / df["pack_size"] * 100).round(2)
    df["unit_label"] = df["unit"].apply(lambda u: "₹/100g" if u == "g" else "₹/100ml")
    return df


def evaluate_platform_subset(
    df_selected: pd.DataFrame,
    allowed_platforms: list[str],
    delivery_fee: float,
    free_delivery_min: float,
    handling_fee: float,
) -> dict | None:
    """
    For a given set of allowed platforms, assign each item to the cheapest
    available platform in that set, then add delivery + handling fees.
    """
    subset = df_selected[df_selected["platform"].isin(allowed_platforms)]
    chosen_rows = []

    for item in df_selected["item_group"].unique():
        item_options = subset[subset["item_group"] == item]
        if item_options.empty:
            return None  # This platform combination cannot fulfill the full list
        cheapest_row = item_options.sort_values("price").iloc[0]
        chosen_rows.append(cheapest_row)

    cart_df = pd.DataFrame(chosen_rows)
    items_subtotal = float(cart_df["price"].sum())

    # Calculate delivery + handling fees per platform actually used in this cart
    total_fees = 0.0
    fee_breakdown = {}
    for platform, group in cart_df.groupby("platform"):
        plat_sub = float(group["price"].sum())
        d_fee = 0.0 if plat_sub >= free_delivery_min else delivery_fee
        plat_fee = d_fee + handling_fee
        total_fees += plat_fee
        fee_breakdown[platform] = {"subtotal": plat_sub, "fee": plat_fee}

    return {
        "platforms_used": sorted(cart_df["platform"].unique().tolist()),
        "items_subtotal": round(items_subtotal, 2),
        "total_fees": round(total_fees, 2),
        "grand_total": round(items_subtotal + total_fees, 2),
        "cart_df": cart_df,
        "fee_breakdown": fee_breakdown,
    }


def optimize_basket(
    df: pd.DataFrame,
    selected_items: list[str],
    delivery_fee: float = 25.0,
    free_delivery_min: float = 500.0,
    handling_fee: float = 5.0,
) -> dict:
    """
    Compare:
      1. Every Single-Store option (Blinkit only, BigBasket only, Zepto only)
      2. Naive Split-Cart (cheapest sticker price per item, ignoring delivery fees)
      3. Smart Optimal Cart (exact lowest grand total AFTER delivery & handling fees)
    """
    df_selected = df[df["item_group"].isin(selected_items)].copy()
    platforms = sorted(df_selected["platform"].unique().tolist())

    # 1. Single-store totals
    single_store_results = {}
    for p in platforms:
        res = evaluate_platform_subset(
            df_selected, [p], delivery_fee, free_delivery_min, handling_fee
        )
        if res:
            single_store_results[p] = res

    # 2. Naive split (allows all platforms, picks lowest item price blindly)
    naive_split = evaluate_platform_subset(
        df_selected, platforms, delivery_fee, free_delivery_min, handling_fee
    )

    # 3. Exact Smart Optimal (tests every possible 1, 2, or 3 platform combination)
    best_result = None
    for r in range(1, len(platforms) + 1):
        for combo in itertools.combinations(platforms, r):
            res = evaluate_platform_subset(
                df_selected, list(combo), delivery_fee, free_delivery_min, handling_fee
            )
            if res and (best_result is None or res["grand_total"] < best_result["grand_total"]):
                best_result = res

    return {
        "single_stores": single_store_results,
        "naive_split": naive_split,
        "smart_optimal": best_result,
    }