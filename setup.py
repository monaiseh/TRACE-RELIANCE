from setuptools import setup, find_packages

setup(
    name="trace-reliance",
    version="0.2.0",
    description="TRACE: Trajectory of Reliance Across Cumulative Experience",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Mohammad Naiseh",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "matplotlib>=3.4",
        "scipy>=1.7",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "jupyter", "nbformat"]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Human Machine Interfaces",
    ],
)
