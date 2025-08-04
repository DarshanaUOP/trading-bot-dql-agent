
from session_state_data import SessionState

MIN_SESSION_COST = 1

class DCA_Calculator:
    def calculate(order,last_session_state):
        # define state
        session_state = SessionState()
        
        # set state if this has a privious session state
        if last_session_state is not None:
            session_state = last_session_state
        
        # 0. calculate filled amount
        session_state.trade_asset = order.cost / order.price
        
        # 1. caclulate profit
        if order.side == 'SELL':
            session_state.trade_profit = (order.price - last_session_state.session_dca) * session_state.trade_asset
        elif order.side == 'BUY':
            session_state.trade_profit = 0.0
        
        # 3. transaction Effective cost
        session_state.trade_effective_cost = order.cost - session_state.trade_profit
        
        # B. calculate session ID
        # C. is new session
        if session_state.session_cost <= MIN_SESSION_COST:
            session_state.session_id += 1
            session_state.is_new_session = True
        else:
            session_state.is_new_session = False
        
        # 4. session total effective cost
        if session_state.is_new_session:
            session_state.session_effective_cost = session_state.trade_effective_cost
        else:
            if order.side == 'BUY':
                session_state.session_effective_cost += session_state.trade_effective_cost
            elif order.side == 'SELL':
                session_state.session_effective_cost -= session_state.trade_effective_cost

        # 2. session total amount
        if session_state.is_new_session:
            session_state.session_asset = session_state.trade_asset
        else:
            if order.side == 'BUY':
                session_state.session_asset += session_state.trade_asset
            elif order.side == 'SELL':
                session_state.session_asset -= session_state.trade_asset

        # A. current assert value
        session_state.session_cost = session_state.session_asset * order.price
        
        # 5. session DCA
        if session_state.session_asset !=0: 
            session_state.session_dca = session_state.session_effective_cost / session_state.session_asset
        else:
            session_state.session_dca = 0
            
        # set additional params
        session_state.date = order.date
        session_state.price = order.price
        
        return session_state