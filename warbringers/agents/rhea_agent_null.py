from warbringers.agents.rhea_agent import RHEAAgent, RHEAConfig



class RHEAAgentNull(RHEAAgent):
    '''
    Helper class to simplify batch processing of RHEA agents witn no-opponent-policy.
    '''

    def __init__(self, deterministic: bool = True, config: RHEAConfig = None):

        config = config if config is not None else RHEAConfig()
        # Override opponent agent to use no-opponent-policy
        config.opponent_agent = None

        super().__init__(deterministic, config)



    def __str__(self):
        return f"RHEAAgentNull(team={self.team}, horizon={self.rhea_config.horizon})"
