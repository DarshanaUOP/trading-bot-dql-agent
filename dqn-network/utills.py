from constant import Constants

class Utills:
    
    @staticmethod
    def get_action(action):
        action_map = {
            0: Constants.HOLD,
            1: Constants.BUY,
            2: Constants.SELL
        }
        return action_map.get(action, 'UNKNOWN')

    @staticmethod
    def get_action_index(action_str):
        action_map = {
            Constants.HOLD: 0,
            Constants.BUY: 1,
            Constants.SELL: 2
        }
        return action_map.get(action_str, -1)
    