import yaml
import os
import time
from threading import Thread, Lock
from loguru import logger
import consts_and_errors as cae

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    logger.warning("watchdog library not available. Hot reload will not work. Install with: pip install watchdog")

class ConfigFileHandler(FileSystemEventHandler):
    """Handler for config file changes"""
    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.last_modified = 0
        self.debounce_seconds = 1  # Prevent multiple rapid reloads
    
    def on_modified(self, event):
        if event.is_directory:
            return
        
        if event.src_path.endswith('config.yaml'):
            current_time = time.time()
            if current_time - self.last_modified > self.debounce_seconds:
                self.last_modified = current_time
                logger.info(f"Config file changed: {event.src_path}")
                # Small delay to ensure file write is complete
                time.sleep(0.1)
                self.config_manager._reload_config()

class ConfigManager:
    def __init__(self):
        self.config = None
        self.template_settings = None
        self.config_path = None
        self.observer = None
        self.config_lock = Lock()
        self.hot_reload_enabled = False

    def load_config(self, config_path='config.yaml', enable_hot_reload=True):
        """Load configuration from YAML file"""
        self.config_path = os.path.abspath(config_path)
        
        # Load config with thread safety
        with self.config_lock:
            success = self._load_config_file()
        
        # Setup hot reload if requested and available
        if enable_hot_reload and success:
            self.enable_hot_reload()
        
        return success
    
    def _load_config_file(self):
        """Internal method to load config file (thread-safe)"""
        try:
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            logger.info(f"Config loaded from: {self.config_path}")
            logger.debug(f"Config content: {self.config}")
            self._apply_config()
            return True
        except Exception as e:
            logger.error(f"Error loading config from {self.config_path}: {e}")
            return False
    
    def _reload_config(self):
        """Internal method for hot reload"""
        try:
            with self.config_lock:
                logger.info("Hot reloading configuration...")
                success = self._load_config_file()
                if success:
                    logger.info("✓ Configuration hot reloaded successfully")
                else:
                    logger.error("✗ Failed to hot reload configuration")
        except Exception as e:
            logger.error(f"Error during hot reload: {e}")
    
    def enable_hot_reload(self):
        """Enable hot reload functionality"""
        if not WATCHDOG_AVAILABLE:
            logger.warning("Cannot enable hot reload: watchdog library not available")
            return False
        
        if self.hot_reload_enabled:
            logger.info("Hot reload already enabled")
            return True
        
        try:
            # Setup file watcher
            config_dir = os.path.dirname(self.config_path)
            self.observer = Observer()
            event_handler = ConfigFileHandler(self)
            self.observer.schedule(event_handler, config_dir, recursive=False)
            self.observer.start()
            
            self.hot_reload_enabled = True
            logger.info(f"✓ Hot reload enabled for config directory: {config_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to enable hot reload: {e}")
            return False
    
    def disable_hot_reload(self):
        """Disable hot reload functionality"""
        if self.observer and self.hot_reload_enabled:
            try:
                self.observer.stop()
                self.observer.join(timeout=5)
                self.hot_reload_enabled = False
                logger.info("✓ Hot reload disabled")
            except Exception as e:
                logger.error(f"Error disabling hot reload: {e}")
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.disable_hot_reload()
    
    def _apply_config(self):
        """Apply configuration settings to consts_and_errors"""
        if self.config:
            # Set template settings from config
            self._update_template_settings_from_config()
                
            # Set TARGET_IMG_H from image_settings.base_height if present
            if 'image_settings' in self.config:
                base_height = self.config['image_settings'].get('base_height')
                if base_height:
                    cae.TARGET_IMG_H = base_height
                    logger.info(f"TARGET_IMG_H updated to {cae.TARGET_IMG_H}")
                scan_types = self.config['image_settings'].get('scan_types_to_process')
                if scan_types is not None:
                    if isinstance(scan_types, list) and all(isinstance(x, str) for x in scan_types):
                        cae.SCAN_TYPES_TO_PROCESS = scan_types
                        logger.info(f"SCAN_TYPES_TO_PROCESS updated to {cae.SCAN_TYPES_TO_PROCESS}")
                    else:
                        logger.warning("scan_types_to_process must be a list of strings; using default value")


    def _update_template_settings_from_config(self, ):
        """Merge template coordinate/dpi settings from config into global settings."""
        try:
            if 'template' not in self.config:
                logger.warning("No template section in config")
                return
            template_section=self.config['template']
            if not isinstance(template_section, dict):
                logger.warning("Invalid template section in config")
                return

            # Collect potential settings dicts
            template_type = template_section.get('type')
            ignore_laser_marks = template_section.get('ignore_laser_marks', False)
            settings = template_section.get('settings')
            logger.debug(f"Template type from config: {template_type}")
            if template_type not in settings.keys():
                logger.warning(f"Template type '{template_type}' not found in settings: {list(settings.keys())}")
                return
            else:
                logger.info(f"Using template type: {template_type}")
            
            
            self.template_settings = settings[template_type]
            self.template_settings['ignore_laser_marks'] = ignore_laser_marks
            
            if 'fiducials' in self.config:
                fiducials_section = self.config['fiducials']
                if not isinstance(fiducials_section, dict):
                    logger.warning("Invalid fiducials section in config")
                    return
                self.template_settings['manual'] = fiducials_section.get('manual', False)
                self.template_settings['manual_points'] = fiducials_section.get('manual_points', None)
                self.template_settings['skip_reference_fid_detection'] = fiducials_section.get('skip_reference_fid_detection', False)
                logger.info(f"Fiducials settings for manual is: {self.template_settings['manual']}")
            else:
                logger.info("No fiducials section in config")
            
        except Exception as e:
            logger.error(f"Error merging template settings from config: {e}")
           
    def get_template_setting(self):
        """Get current template setting (thread-safe)"""
        with self.config_lock:
            val=self.template_settings.copy()
            logger.info(f"Retrieving current template setting:{val}")
            return val
    
    def get_available_templates(self):
        """Get list of available template types"""
        return list(self.template_settings.keys())
    
    def get_template_rotation(self):
        """Get the rotation setting for the current template"""
        with self.config_lock:
            if self.config and 'template' in self.config:
                return self.config['template'].get('rotate', 0)
            return 0

    def get_api_settings(self):
        """Get API host and port from config"""
        with self.config_lock:
            if self.config and 'api' in self.config:
                host = self.config['api'].get('host', '0.0.0.0')
                port = self.config['api'].get('port', 5001)
                logger.debug(f"API settings: host={host}, port={port}")
                return host, port
            logger.debug("Using default API settings: host=0.0.0.0, port=5001")
            return '0.0.0.0', 5001
    
    def get_config_status(self):
        """Get current configuration status"""
        return {
            "config_loaded": self.config is not None,
            "config_path": self.config_path,
            "hot_reload_enabled": self.hot_reload_enabled,
            "watchdog_available": WATCHDOG_AVAILABLE,
            "current_config": self.config
        }

# Global instance
config_manager = ConfigManager()