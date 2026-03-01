from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    mode = LaunchConfiguration('mode')
    params_file = LaunchConfiguration('params_file')

    default_params = PathJoinSubstitution([
        FindPackageShare('gap_follow_alt'),
        'config',
        'gap_follow_params.yaml',
    ])

    reactive = Node(
        package='gap_follow_alt',
        executable='reactive_node',
        name='reactive_node',
        output='screen',
        parameters=[params_file],
        condition=IfCondition(PythonExpression(["'", mode, "' == 'reactive'"]))
    )

    disparity = Node(
        package='gap_follow_alt',
        executable='disparity_extender_node',
        name='disparity_extender_node',
        output='screen',
        parameters=[params_file],
        condition=IfCondition(
            PythonExpression(["'", mode, "' == 'disparity'"])
        )
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'mode',
            default_value='reactive',
            description='Which node to run: reactive or disparity'
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Path to ROS params YAML used by the selected node'
        ),
        reactive,
        disparity,
    ])
