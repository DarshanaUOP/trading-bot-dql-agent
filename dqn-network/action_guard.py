from constant import Constants


def sanitize_action(action, wallet, trade_asset, min_usd_for_buy=None):
    """Normalize invalid actions to legal wallet-safe actions.

    Rules:
    - HOLD or SELL with zero asset is forced to BUY.
    - BUY with insufficient USD is forced to HOLD.
    """
    if min_usd_for_buy is None:
        min_usd_for_buy = Constants.FIXED_TRADE_COST

    asset_balance = wallet.get_balance(trade_asset)
    if action in (0, 2) and asset_balance == 0:
        return 1  # BUY when holding nothing

    usd_balance = wallet.get_balance(Constants.USD)
    if action == 1 and usd_balance < min_usd_for_buy:
        return 0  # HOLD when broke

    return action
