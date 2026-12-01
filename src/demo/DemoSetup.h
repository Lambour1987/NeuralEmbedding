//1-12-2026

#pragma once

#include "Sequential.h"

struct DemoNetworks {
    Sequential online;
    Sequential mini_batch;
    Sequential leaky;
    Sequential diagnostic;
    Sequential gradient_descent;
    Sequential momentum;
    Sequential adam;
};

DemoNetworks create_demo_networks();