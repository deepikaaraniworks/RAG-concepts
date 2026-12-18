from mcp.server.mcpserver import MCPServer

# Initialize the MCP Server
mcp = MCPServer("InventoryMCP")

# In-memory list to store product dictionaries
inventory: list[dict] = []


# Helper function to find a product dictionary by its ID
def find_product(product_id: str) -> dict | None:
    clean_id = product_id.strip().upper()
    for item in inventory:
        if item["product_id"] == clean_id:
            return item
    return None


# 1. Add Product
@mcp.tool()
def add_product(product_id: str, name: str, price: float, quantity: int) -> str:
    """Add a new product with Product ID, name, price, and quantity to the inventory."""
    clean_id = product_id.strip().upper()
    clean_name = name.strip()

    # Input validation
    if not clean_id or not clean_name:
        return "Error: Product ID and name cannot be empty."
    if price < 0:
        return "Error: Price cannot be negative."
    if quantity < 0:
        return "Error: Product quantity cannot be negative."
    if find_product(clean_id) is not None:
        return f"Error: Product ID '{clean_id}' already exists."

    product = {
        "product_id": clean_id,
        "name": clean_name,
        "price": round(price, 2),
        "quantity": quantity
    }
    inventory.append(product)
    return f"Success: Added '{clean_name}' (ID: {clean_id}, Price: {price}, Qty: {quantity})."


# 2. View All Products
@mcp.tool()
def view_all_products() -> list[dict] | str:
    """View all products currently stored in the inventory."""
    if not inventory:
        return "Inventory is currently empty."
    return inventory


# 3. Search Product by ID
@mcp.tool()
def search_product_by_id(product_id: str) -> dict | str:
    """Search for a specific product using its Product ID."""
    if not product_id.strip():
        return "Error: Product ID cannot be empty."

    product = find_product(product_id)
    if product is None:
        return f"Product with ID '{product_id.strip().upper()}' not found."
    return product


# 4. Update Product Quantity
@mcp.tool()
def update_product_quantity(product_id: str, new_quantity: int) -> str:
    """Update the stock quantity of an existing product by its Product ID."""
    if not product_id.strip():
        return "Error: Product ID cannot be empty."
    if new_quantity < 0:
        return "Error: Quantity cannot be negative."

    product = find_product(product_id)
    if product is None:
        return f"Product with ID '{product_id.strip().upper()}' not found."

    old_qty = product["quantity"]
    product["quantity"] = new_quantity
    return f"Updated '{product['name']}' (ID: {product['product_id']}) quantity from {old_qty} to {new_quantity}."


# 5. Delete Product
@mcp.tool()
def delete_product(product_id: str) -> str:
    """Delete a product from the inventory using its Product ID."""
    if not product_id.strip():
        return "Error: Product ID cannot be empty."

    product = find_product(product_id)
    if product is None:
        return f"Product with ID '{product_id.strip().upper()}' not found."

    inventory.remove(product)
    return f"Deleted '{product['name']}' (ID: {product['product_id']}) from inventory."


# 6. Display Low Stock Products (Quantity below 5)
@mcp.tool()
def get_low_stock_products() -> list[dict] | str:
    """Display all products that have a quantity below 5."""
    low_stock = [item for item in inventory if item["quantity"] < 5]
    if not low_stock:
        return "No low-stock products found (all products have 5 or more in stock)."
    return low_stock


# Run the MCP Server
if __name__ == "__main__":
    mcp.run()
