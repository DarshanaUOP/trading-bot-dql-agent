class Order:
    def __init__(self, order_id=None, date='', symbol='', price=0.0, cost=0.0, side='', status='', type=''):
        self.order_id = order_id
        self.date = date
        self.symbol = symbol
        self.price = price
        self.cost = cost
        self.side = side
        self.status = status
        self.type = type