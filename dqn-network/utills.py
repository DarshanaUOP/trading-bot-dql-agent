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
    