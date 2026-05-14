from setuptools import setup, find_packages

setup(
    name="spider",
    version="0.1.0",
    description="SPIDER: Semi-supervised Privacy-preserving Intrusion detection with Drift-aware continual lEaRning",
    author="IIT Hyderabad",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "tensorflow>=2.12.0",
        "scikit-learn>=1.2.0",
        "pandas>=1.5.0",
        "numpy>=1.23.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
    python_requires=">=3.10",
)
