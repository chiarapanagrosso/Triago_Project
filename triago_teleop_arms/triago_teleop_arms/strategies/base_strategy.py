from abc import ABC, abstractmethod

class InputStrategy(ABC):
    @abstractmethod
    def init_strategy(self, manager):
        """Initialize the strategy with a reference to the TargetManager."""
        pass
