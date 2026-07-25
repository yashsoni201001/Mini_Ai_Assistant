import pandas as pd

df = pd.read_excel("dataset/Online Retail.xlsx")

df["Revenue"] = df["Quantity"] * df["UnitPrice"]


def get_total_revenue():
    """total revenue"""
    total_revenue = df["Revenue"].sum()
    return round(total_revenue, 2)


def get_top_products():
    """top 3 products by revenue."""
    top_products = (df.groupby("Description")["Revenue"].sum().sort_values(ascending=False).head(3))
    return top_products


def get_top_country():
    """Return the country with the highest revenue."""
    top_country = (df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(1))
    return top_country

if __name__ == "__main__":
    print("Total Revenue:")
    print(get_total_revenue())

    print("\n Top 3 Products:")
    print(get_top_products())

    print("\n Top Revenue Country:")
    print(get_top_country())

