"""Domain exceptions. Every rejection the engine emits maps to one of these."""


class BondPricerError(Exception):
    """Base class for all engine errors."""


class TermSheetError(BondPricerError):
    """A term sheet violates a structural or conventional constraint."""


class SettlementError(BondPricerError):
    """A settlement date is outside the bond's live window."""


class QuoteError(BondPricerError):
    """A market quote is malformed or economically impossible."""


class SolverError(BondPricerError):
    """A root solve failed to converge or had no root."""
