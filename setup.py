# setup.py
from setuptools import setup, find_packages

setup(
    name="hdtmm",
    version="0.2.0",
    description="Heterogeneous Data Type Mixture Model",
    author="Alan D. Kaplan",
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.18",
        "scipy>=1.4",
        "pandas>=1.0"
    ],
    packages=find_packages(include=["hdtmm", "hdtmm.*"]),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
