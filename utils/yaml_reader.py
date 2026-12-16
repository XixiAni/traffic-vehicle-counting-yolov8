import yaml
import os
from typing import Any


class YamlReader:
    """
    YAML配置文件读取工具类。

    提供统一的配置读取入口，支持点式路径嵌套取值、默认值兜底，  
    规避原生yaml读取的索引繁琐、异常不友好等问题。  
    所有方法均为类方法，无需实例化即可调用。  
    """

    @classmethod
    def _get_abs_path(cls, sub_dir: str, filename: str) -> str:
        """
        拼接项目根目录下指定子目录的文件绝对路径。

        Args:
            sub_dir: 子目录名称，如 config / data
            filename: 文件名称（含后缀）

        Returns:
            str: 文件的完整绝对路径
        """
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base_dir, sub_dir, filename)

    @classmethod
    def _get_by_dot_path(cls, data: dict, key_path: str) -> Any:
        """通过点分隔的路径从嵌套字典中取值。

        Args:
            data: 原始字典数据
            key_path: 点分隔的嵌套键路径，如 'detect.conf_thresh'

        Returns:
            Any: 路径对应的值

        Raises:
            KeyError: 路径中某一层级的键不存在时抛出
        """
        keys = key_path.split(".")
        current_node = data
        for key in keys:
            if key not in current_node:
                raise KeyError(f"配置节点缺失：{key_path}，层级 [{key}] 不存在")
            current_node = current_node[key]
        return current_node

    @classmethod
    def read_file(cls, filename: str, sub_dir: str = "config") -> dict:
        """读取指定目录下的YAML配置文件。

        Args:
            filename: 配置文件名称
            sub_dir: 子目录名称，默认 config

        Returns:
            dict: 解析后的YAML配置字典

        Raises:
            FileNotFoundError: 配置文件不存在时抛出
            ValueError: YAML格式解析失败时抛出
        """
        file_path = cls._get_abs_path(sub_dir, filename)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"配置文件不存在：{file_path}")

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return data
        except yaml.YAMLError as e:
            raise ValueError(f"YAML文件格式错误：{file_path}，异常：{str(e)}") from e

    @classmethod
    def get(cls, filename: str, key_path: str, default: Any = None, sub_dir: str = "config") -> Any:
        """读取配置文件的指定节点值，支持默认值兜底。

        Args:
            filename: 配置文件名称
            key_path: 点分隔的嵌套键路径
            default: 默认值，键读取失败时返回
            sub_dir: 子目录名称，默认 config

        Returns:
            Any: 配置节点对应的值，读取失败返回default
        """
        try:
            data = cls.read_file(filename, sub_dir=sub_dir)
            return cls._get_by_dot_path(data, key_path)
        except (KeyError, FileNotFoundError, ValueError):
            return default
