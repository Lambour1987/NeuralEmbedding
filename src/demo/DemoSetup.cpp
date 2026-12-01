// 1-12-2026

#include "DemoSetup.h"

#include "NetworkFactory.h"

DemoNetworks create_demo_networks() {
    return DemoNetworks{
        create_network(),
        create_network(),
        create_leaky_network(),
        create_network(),
        create_network(),
        create_network(),
        create_network()
    };
}