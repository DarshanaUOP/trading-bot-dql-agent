
from session_state_data import SessionState
from constant import Constants

MIN_SESSION_COST = 0 # Minimum cost to consider a session as new

class DCA_Calculator:
    def calculate(order,last_session_state):
        
        # print(f"calc: order index {order.order_id}-price:{order.price}-action: {order.side}")
        
        # define session state
        session_state = SessionState()
                    
        # define temporary variables for calculation
        temp_session_id = 0
        temp_is_new_session = False
        temp_trade_asset = 0.0
        temp_trade_profit = 0.0
        temp_trade_effective_cost = 0.0
        temp_session_effective_cost = 0.0
        temp_session_asset = 0.0
        temp_session_market_value = 0.0
        temp_session_dca = 0.0
        
        # set state if this has a privious session state
        if last_session_state is not None:
            # session_state = last_session_state
            temp_session_id = last_session_state.session_id
            temp_is_new_session = last_session_state.is_new_session
            temp_trade_asset = last_session_state.trade_asset
            temp_trade_profit = last_session_state.trade_profit
            temp_trade_effective_cost = last_session_state.trade_effective_cost
            temp_session_effective_cost = last_session_state.session_effective_cost
            temp_session_asset = last_session_state.session_asset
            temp_session_market_value = last_session_state.session_market_value
            temp_session_dca = last_session_state.session_dca
        
        if order.side == Constants.HOLD:
            # if order is HOLD, return the last session state
            session_state.date = last_session_state.date
            session_state.price = last_session_state.price
            session_state.session_id = last_session_state.session_id
            session_state.is_new_session = False
            
            session_state.trade_asset = 0.0
            session_state.trade_profit = 0.0
            session_state.trade_effective_cost = 0.0
            
            session_state.session_effective_cost = last_session_state.session_effective_cost
            session_state.session_asset = last_session_state.session_asset
            session_state.session_market_value = last_session_state.session_market_value
            session_state.session_dca = last_session_state.session_dca
            
            # print(f"Hold detected - order Id: {order.order_id}, {order.price} - {session_state.session_dca}")
            return session_state
        
        # 0. calculate filled amount
        temp_trade_asset = order.cost / order.price
        
        # 1. caclulate profit
        if order.side == Constants.SELL:
            temp_trade_profit = (order.price - temp_session_dca) * temp_trade_asset
        elif order.side == Constants.BUY:
            temp_trade_profit = 0.0
        
        # 3. transaction Effective cost
        temp_trade_effective_cost = order.cost - temp_trade_profit
        
        # B. calculate session ID
        # C. is new session
        if temp_session_market_value <= MIN_SESSION_COST:
            temp_session_id += 1
            temp_is_new_session = True
        else:
            temp_is_new_session = False
        
        # 4. session total effective cost
        if temp_is_new_session:
            temp_session_effective_cost = temp_trade_effective_cost
        else:
            if order.side == Constants.BUY:
                temp_session_effective_cost += temp_trade_effective_cost
            elif order.side == Constants.SELL:
                temp_session_effective_cost -= temp_trade_effective_cost

        # 2. session total amount
        if temp_is_new_session:
            temp_session_asset = temp_trade_asset
        else:
            if order.side == Constants.BUY:
                temp_session_asset += temp_trade_asset
            elif order.side == Constants.SELL:
                temp_session_asset -= temp_trade_asset

        # A. current assert value
        temp_session_market_value = temp_session_asset * order.price
        
        # 5. session DCA
        if temp_session_asset !=0: 
            temp_session_dca = temp_session_effective_cost / temp_session_asset
        else:
            temp_session_dca = 0
            
        # set new state params
       
        session_state.date = order.date
        session_state.price = order.price
        session_state.session_id = temp_session_id
        session_state.is_new_session = temp_is_new_session
        
        session_state.trade_asset = temp_trade_asset
        session_state.trade_profit = temp_trade_profit
        session_state.trade_effective_cost = temp_trade_effective_cost
        
        session_state.session_effective_cost = temp_session_effective_cost
        session_state.session_asset = temp_session_asset
        session_state.session_market_value = temp_session_market_value
        session_state.session_dca = temp_session_dca

        return session_state