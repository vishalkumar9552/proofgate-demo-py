def apply_discount(price: int, pct: int) -> int:
    if pct < 0 or pct > 100:
        raise ValueError("pct must be between 0 and 100")
    discount = (price * pct) // 100
    return price - discount
