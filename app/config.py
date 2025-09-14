"""
Configuration module that loads environment variables exclusively from .env file.
This ensures that the app only uses .env file and ignores OS environment variables.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import dotenv_values

class Config:
    """Configuration class that loads values only from .env file"""
    
    def __init__(self, env_file: str = ".env"):
        """
        Initialize configuration by loading .env file.
        
        Args:
            env_file: Path to the .env file (default: ".env")
        """
        # Find the .env file relative to the project root
        self.env_file_path = self._find_env_file(env_file)
        
        # Load environment variables only from .env file
        self.env_vars = dotenv_values(self.env_file_path) if self.env_file_path else {}
        
        if not self.env_file_path:
            raise FileNotFoundError(f"Could not find {env_file} file in project directory")
            
        if not self.env_vars:
            raise ValueError(f"No environment variables loaded from {self.env_file_path}")
    
    def _find_env_file(self, env_file: str) -> Optional[Path]:
        """Find the .env file starting from current directory and moving up"""
        
        current_dir = Path.cwd()
        
        # Check current directory and parent directories
        for directory in [current_dir] + list(current_dir.parents):
            env_path = directory / env_file
            if env_path.exists():
                return env_path
        
        return None
    
    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """
        Get environment variable value from .env file only.
        
        Args:
            key: Environment variable name
            default: Default value if key not found
            
        Returns:
            Value from .env file or default
        """
        return self.env_vars.get(key, default)
    
    def get_required(self, key: str) -> str:
        """
        Get required environment variable from .env file only.
        Raises ValueError if not found.
        
        Args:
            key: Environment variable name
            
        Returns:
            Value from .env file
            
        Raises:
            ValueError: If key not found in .env file
        """
        value = self.env_vars.get(key)
        if value is None:
            raise ValueError(f"Required environment variable '{key}' not found in .env file")
        return value
    
    def get_bool(self, key: str, default: bool = False) -> bool:
        """
        Get boolean environment variable from .env file only.
        
        Args:
            key: Environment variable name
            default: Default boolean value
            
        Returns:
            Boolean value
        """
        value = self.get(key)
        if value is None:
            return default
        return value.lower() in ('true', '1', 'yes', 'on')
    
    def get_int(self, key: str, default: int = 0) -> int:
        """
        Get integer environment variable from .env file only.
        
        Args:
            key: Environment variable name
            default: Default integer value
            
        Returns:
            Integer value
        """
        value = self.get(key)
        if value is None:
            return default
        
        try:
            return int(value)
        except ValueError:
            raise ValueError(f"Environment variable '{key}' must be an integer, got: {value}")
    
    def list_all(self) -> dict:
        """List all environment variables loaded from .env file"""
        return dict(self.env_vars)
    
    @property
    def pinecone_api_key(self) -> str:
        """Get Pinecone API key"""
        return self.get_required("PINECONE_API_KEY")
    
    @property
    def pinecone_environment(self) -> str:
        """Get Pinecone environment"""
        return self.get_required("PINECONE_ENVIRONMENT")
    
    @property
    def groq_api_key(self) -> str:
        """Get Groq API key"""
        return self.get_required("GROQ_API_KEY")
    
    @property  
    def openai_api_key(self) -> Optional[str]:
        """Get OpenAI API key (optional)"""
        return self.get("OPENAI_API_KEY")


# Global config instance
config = Config()
