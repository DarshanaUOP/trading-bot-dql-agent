class Utills:
    HOLD = 'HOLD'
    BUY = 'BUY'
    SELL = 'SELL'
     
    @staticmethod
    def get_action(action):
        action_map = {
            0: Utills.HOLD,
            1: Utills.BUY,
            2: Utills.SELL
        }
        return action_map.get(action, 'UNKNOWN')