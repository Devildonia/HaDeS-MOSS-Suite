from . import moss_anypaint_nodes, moss_background_nodes, moss_compare_nodes, moss_control_nodes, moss_depth_nodes, moss_detailer_nodes, moss_enhancer_nodes, moss_image_saver_nodes, moss_imagecompare_nodes, moss_loader_nodes, moss_lora_nodes, moss_merger_nodes, moss_metadata_nodes, moss_pipeline_nodes, moss_prompt_nodes, moss_prompt_server, moss_sampler_nodes, moss_saver_nodes, moss_storyboard_nodes, moss_telemetry_nodes, moss_textcheck_nodes

__version__ = "1.3.0"

# the Dev Tools (measurement nodes) live in the git repository only; the Comfy Registry package leaves them out
import logging
import os

# absent in the Registry package (expected, silent); present but broken in a git checkout: logged with its traceback (audit 0.8.1)
# (a name bound in the package first would make `from . import moss_dev_nodes` return it instead of importing)
_dev_nodes = None
if os.path.exists(os.path.join(os.path.dirname(__file__), "moss_dev_nodes.py")):
    try:
        from . import moss_dev_nodes as _dev_nodes
    except Exception:  # the rest of the pack still loads; the log says why the two Dev Tools are missing
        logging.getLogger(__name__).exception("HaDeS MOSS Suite: the Dev Tools (moss_dev_nodes.py) failed to import")

_MODULES = (moss_loader_nodes, moss_merger_nodes, moss_saver_nodes, moss_lora_nodes, moss_metadata_nodes, moss_pipeline_nodes, moss_control_nodes, moss_depth_nodes, moss_enhancer_nodes, moss_prompt_nodes, moss_sampler_nodes, moss_storyboard_nodes, moss_background_nodes, moss_detailer_nodes, moss_anypaint_nodes, moss_image_saver_nodes, moss_compare_nodes, moss_imagecompare_nodes, moss_textcheck_nodes, moss_telemetry_nodes) + ((_dev_nodes,) if _dev_nodes else ())
NODE_CLASS_MAPPINGS = {k: v for m in _MODULES for k, v in m.NODE_CLASS_MAPPINGS.items()}
# the node library lists categories in the order their first node is registered: sorted by category, 1 Generate ... 6 Dev Tools come
# out in their numbers (stable: each category keeps its nodes in the order above) (1.0.8)
NODE_CLASS_MAPPINGS = dict(sorted(NODE_CLASS_MAPPINGS.items(), key=lambda kv: str(getattr(kv[1], "CATEGORY", ""))))
# every node with an info output records it, so the MOSS Image Saver reads the pipeline without Suite Telemetry (1.0.7)
from .moss_common import wrap_for_registry  # noqa: E402
for _cls in NODE_CLASS_MAPPINGS.values():
    wrap_for_registry(_cls)
NODE_DISPLAY_NAME_MAPPINGS = {k: v for m in _MODULES for k, v in m.NODE_DISPLAY_NAME_MAPPINGS.items()}
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
