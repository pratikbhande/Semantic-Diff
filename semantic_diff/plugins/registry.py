import sys
from semantic_diff.plugins.base import AbstractDimension

if sys.version_info >= (3, 10):
    from importlib.metadata import entry_points
else:
    try:
        from importlib_metadata import entry_points
    except ImportError:
        entry_points = lambda group: []

class PluginRegistry:
    def __init__(self):
        self._plugins = {}
        
    def register(self, plugin: AbstractDimension):
        self._plugins[plugin.name] = plugin
        
    def list(self) -> dict[str, AbstractDimension]:
        return self._plugins.copy()
        
    def discover(self):
        eps = entry_points(group="semantic_diff.dimensions")
        for ep in eps:
            try:
                plugin_cls = ep.load()
                plugin = plugin_cls()
                self.register(plugin)
            except Exception as e:
                import structlog
                logger = structlog.get_logger()
                logger.warning("plugin_load_failed", name=ep.name, error=str(e))

registry = PluginRegistry()
