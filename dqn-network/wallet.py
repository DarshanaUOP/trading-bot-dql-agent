class Wallet:
    def __init__(self, initial_balances=None):
        """
        Initializes a wallet with optional initial balances.
        Example: {'USD': 10000, 'BTC': 0, 'ETH': 0}
        """
        if initial_balances is None:
            initial_balances = {'USD': 10000, 'BTC': 0.0, 'ETH': 0.0}

        self.balances = initial_balances.copy()

    def deposit(self, asset, amount):
        self._check_asset(asset)
        self.balances[asset] += amount

    def withdraw(self, asset, amount):
        self._check_asset(asset)
        if self.balances[asset] < amount:
            # raise ValueError(f"Not enough {asset} to withdraw. Requested: {amount}, Available: {self.balances[asset]}")
            amount = self.balances[asset]
        self.balances[asset] -= amount
        return amount # available amount to withdraw

    def add_asset(self, asset, initial_amount):
        """
        Adds a new asset to the wallet with an initial amount.
        Raises ValueError if the asset already exists.
        """
        if asset in self.balances:
            raise ValueError(f"Asset '{asset}' already exists in the wallet.")
        self.balances[asset] = initial_amount

    def get_balance(self, asset):
        self._check_asset(asset)
        return self.balances[asset]

    def total_value(self, prices):
        """
        Calculates the total value of the wallet in USD.
        prices: dict like {'BTC': 29000, 'ETH': 1800}
        Assumes USD is 1:1
        """
        total = self.balances.get('USD', 0)
        for asset, amount in self.balances.items():
            if asset != 'USD':
                total += amount * prices.get(asset, 0)
        return total

    def _check_asset(self, asset):
        if asset not in self.balances:
            raise KeyError(f"Asset '{asset}' not found in wallet.")

    def __str__(self):
        return f"Wallet balances: {self.balances}"
