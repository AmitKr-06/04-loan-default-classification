from setuptools import find_packages, setup


def get_requirements(file_path: str) -> list[str]:
    """Reads requirements.txt and returns a clean list of dependencies"""
    with open(file_path) as f:
        requirements = f.readlines()
        requirements = [req.replace("\n", "") for req in requirements]

        if "-e ." in requirements:
            requirements.remove("-e .")

    return requirements

setup(
    name= "loan-default-classification",
    version="0.0.1",
    author= "Amit Kumar",
    author_email= "amiitaimlengg@gmail.com",
    packages= find_packages(),
    install_requires=get_requirements("requirements.txt")
)

