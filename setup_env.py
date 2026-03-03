from azureml.core import Workspace, Environment
from azureml.core.conda_dependencies import CondaDependencies

# connect to workspace
ws = Workspace(
    subscription_id="629aebd8-fc6c-4b17-bde4-b9591dec7e2f",
    resource_group="mlops-rg",
    workspace_name="mlops-workspace"
)

print("Connected to workspace:", ws.name)

# Create environment
env = Environment(name='mlops-env')

# Define conda dependencies
conda_dep = CondaDependencies()
conda_dep.add_conda_package('numpy')
conda_dep.add_conda_package('pandas')
conda_dep.add_conda_package('scikit-learn')
conda_dep.add_pip_package('mlflow')
conda_dep.add_pip_package('azureml-mlflow')

# Assign dependencies
env.python.conda_dependencies = conda_dep

# Register environment
env.register(workspace=ws)

print(f'Environment {env.name} registered successfully!')