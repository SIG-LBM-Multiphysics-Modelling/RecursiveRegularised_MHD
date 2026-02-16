#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include <vector>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <iomanip>
#include "VTKWriter_OT2D.h"
using namespace std;

const bool plot_vtk = true;

typedef Kokkos::View<double*> View1DArray;
typedef Kokkos::View<double**> View2DArray;
typedef Kokkos::View<double***> View3DArray;

struct D2Q9{
  // lattice velocities
    static constexpr double cs2 = 1./3.;
    static constexpr double cs4 = cs2*cs2;
    static constexpr double cs6 = cs4*cs2;
    static constexpr double cs8 = cs6*cs2;
    static constexpr int dim = 2;
    static constexpr int np = 9;
    static constexpr int half = (int)(np - 1)/2;
    const int cx[np];
    const int cy[np];
    const double wf[np];

    D2Q9():
        cx{0, -1, -1, -1,  0,  1, 1, 1, 0},
        cy{0,  1,  0, -1, -1, -1, 0, 1, 1},
        // Weight factors for lattice directions
        wf{4/9., 1/36., 1/9., 1/36., 1/9., 1/36., 1/9., 1/36., 1/9.} {}
};

struct MHD2Q5{
  // lattice velocities
    static constexpr int dim = 2;
    static constexpr int np = 5;
    static constexpr int half = (int)(np - 1)/2;
    const int cx[np];
    const int cy[np];
    const double wf[np];

    MHD2Q5():
        cx{0, -1,  0, 1, 0},
        cy{0,  0, -1, 0, 1},
        // Weight factors for lattice directions
        wf{1/3., 1/6., 1/6., 1/6., 1/6.} {}
};

struct Params{
    static constexpr double rho0 = 1.;
    static constexpr double Reynolds = 200.*M_PI;
    static constexpr double Prm = 1.;
    static constexpr double v0_phys = 2.;
    static constexpr double b0_phys = v0_phys;
    static constexpr double nx_phys = 2.*M_PI;
    static constexpr double ny_phys = nx_phys;
    static constexpr double Tmax_phys = 1.0;
    static constexpr int nx = 1024;
    static constexpr int ny = nx;
    static constexpr double Scale_length = nx_phys/(nx-1);
    static constexpr double v0 = 0.1/(2.*M_PI);
    static constexpr double Scale_velocity = v0_phys/v0;
    static constexpr double Scale_time = Scale_length/Scale_velocity;
    static constexpr double Scale_viscosity = Scale_length*Scale_length/Scale_time;
    static constexpr double Scale_vorticity = 1./Scale_time;
    static constexpr double Scale_energy = Scale_velocity*Scale_velocity;
    static constexpr double Scale_enstrophy = Scale_velocity*Scale_velocity/(Scale_length*Scale_length);
    static constexpr double Scale_magneticfield = Scale_velocity;
    static constexpr double b0 = b0_phys/Scale_magneticfield;
    static constexpr double ni = v0_phys*2.*M_PI/Reynolds/Scale_viscosity;
    static constexpr double tau = ni*3.+0.5;
    static constexpr double omega = 1./tau;
    static constexpr double omega1 = 1.-omega;
    static constexpr double eta = ni/Prm;
    static constexpr double tauMHD = eta*3.+0.5;
    static constexpr double omegaMHD = 1./tauMHD;
    static constexpr double omega1MHD = 1.-omegaMHD;
    static constexpr int nsteps = (int)(Tmax_phys/Scale_time)+1;
    static constexpr int n_out = (int)(0.1/Scale_time);
};

void writeData(const std::string& data_path, double i, double Scale_time,
                double Jmax, double Vortmax, double divBmax,
                double kinetic_energy, 
                double kinetic_enstrophy, double magnetic_energy, 
                double magnetic_enstrophy, double Scale_vorticity, 
                double Scale_energy, double Scale_enstrophy, 
                bool first_write){

    // If it's the first write, open in trunc mode to clear previous contents
    std::ios_base::openmode mode = first_write ? std::ios::trunc : std::ios::app;
    
    std::ofstream data_output(data_path, mode);
    if (!data_output.is_open()) {
        std::cerr << "Failed to open file: " << data_path << std::endl;
        return;
    }

    // Write formatted data
    data_output << i *Scale_time << "\t"
                << Jmax * Scale_vorticity << "\t"
                << Vortmax * Scale_vorticity << "\t"
                << divBmax << "\t"
                << kinetic_energy * Scale_energy << "\t"
                << kinetic_enstrophy * Scale_enstrophy << "\t"
                << magnetic_energy * Scale_energy << "\t"
                << magnetic_enstrophy * Scale_enstrophy << "\n";

    data_output.close();
}

void initial_state(View2DArray rho, View2DArray u, View2DArray v, View3DArray f,
                   View2DArray bx, View2DArray by, View3DArray gx, View3DArray gy, 
                    const D2Q9 lattice, const MHD2Q5 mlattice, const Params parameters) {

    // Kokkos lambda for initialization
    Kokkos::parallel_for("InitializeState",
    Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {parameters.nx, parameters.ny}),
    KOKKOS_LAMBDA(const int x, const int y) {

        double R = parameters.rho0;
        double U = -sin(2.*M_PI*y/(parameters.ny-1))*parameters.v0;
        double V = sin(2.*M_PI*x/(parameters.nx-1))*parameters.v0;
        double BX = -sin(2.*M_PI*y/(parameters.ny-1))*parameters.b0;
        double BY = sin(4.*M_PI*x/(parameters.nx-1))*parameters.b0;
        
        rho(x, y) = R;
        u(x, y) = U;
        v(x, y) = V;
        bx(x, y) = BX;
        by(x, y) = BY;
        
        double U2 = U*U;
        double V2 = V*V;
        double cx2_s, cy2_s;
        double first_order, second_order, third_order, fourth_order;

        for (int k = 0; k < lattice.np; k++) {
            cx2_s = lattice.cx[k] * lattice.cx[k] - lattice.cs2;
            cy2_s = lattice.cy[k] * lattice.cy[k] - lattice.cs2;
            first_order = 1./lattice.cs2*(U*lattice.cx[k] + V*lattice.cy[k]);
            second_order = 1./(2.*lattice.cs4) * (
                cx2_s * U2 + cy2_s * V2 +
                2.*lattice.cx[k]*lattice.cy[k]*U*V
            );
            third_order = 1./(2.*lattice.cs6)*(
                cx2_s*lattice.cy[k]*U2*V +
                cy2_s*lattice.cx[k]*U*V2
            );
            fourth_order = 1./(4.*lattice.cs8)*(cx2_s * cy2_s * U2 * V2);

            f(x, y, k) = lattice.wf[k] * R  * (1. + first_order + second_order + third_order + fourth_order) +
                lattice.wf[k]/(2.*lattice.cs4) * (
                    0.5*(BX*BX+BY*BY)*(lattice.cx[k]*lattice.cx[k]+lattice.cy[k]*lattice.cy[k]) -
                    pow(lattice.cx[k]*BX+lattice.cy[k]*BY, 2)
                ) ;
        }

        for(int k=0; k<mlattice.np; k++) {
            gx(x, y, k) = mlattice.wf[k]*(BX + 3.*mlattice.cy[k]*(V*BX-BY*U));
            gy(x, y, k) = mlattice.wf[k]*(BY + 3.*mlattice.cx[k]*(U*BY-BX*V));
        }
    }
    );
    Kokkos::fence(); 
}

void algoLB(View3DArray f, View3DArray gx, View3DArray gy, View2DArray rho, View2DArray u, View2DArray v, 
    View2DArray bx, View2DArray by, View2DArray current,
    const D2Q9 lattice, const MHD2Q5 mlattice, const Params parameters){

    // Kokkos parallel loop for the lattice Boltzmann algorithm
    Kokkos::parallel_for("LBAlgorithm",
    Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {parameters.nx, parameters.ny}),
    KOKKOS_LAMBDA(const int x, const int y) {

        double RHO, U, V;
        RHO = U = V = 0.0;
        for (int k=0; k<lattice.np; k++){
            RHO += f(x, y, k);
            U += lattice.cx[k] * f(x, y, k);
            V += lattice.cy[k] * f(x, y, k);
        }
        U /= RHO;
        V /= RHO;

        double BX, BY, JZ;
        BX = BY = JZ = 0.0;
        for (int k=0; k<mlattice.np; k++){
            BX += gx(x, y, k);
            BY += gy(x, y, k);
        }
        JZ = -3.*parameters.omegaMHD*(-gy(x, y, 1) + gy(x, y, 3) + gx(x, y, 2) - gx(x, y, 4) - 2.*(U*BY-V*BX));

        double Fx = 0.;
        U += 0.5*Fx/RHO;
        double Fy = 0.;
        V += 0.5*Fy/RHO;
        
        rho(x, y) = RHO;
        u(x, y) = U;
        v(x, y) = V;
        bx(x, y) = BX;
        by(x, y) = BY;
        current(x, y) = JZ;

        double U2 = U*U;
        double V2 = V*V;
        double UV = U*V;
        double BX2 = BX*BX;
        double BY2 = BY*BY;
        double BXY = BX*BY;

double axx_2 = 0., ayy_2 = 0., axy_2 = 0.;
        for(int k=0; k<lattice.np; k++)
        {
                const double cxk = (double)lattice.cx[k];
        const double cyk = (double)lattice.cy[k];

        // Compact Hermite polynomials for D2 (raw, not normalized by cs)
        // H2:
        const double H2_xx = cxk*cxk - lattice.cs2;
        const double H2_yy = cyk*cyk - lattice.cs2;
        const double H2_xy = cxk*cyk;
        const double cx2 = cxk*cxk, cy2 = cyk*cyk;

        const double first_order = 3.*(U*cxk+V*cyk);
        const double second_order = 4.5*pow(U*cxk+V*cyk,2)-1.5*(U2+V2);
        const double third_order = 1./(2.*lattice.cs6)*(H2_xx *cyk*U2*V+H2_yy*cxk*U*V2);
        const double fourth_order = 1./(4.*lattice.cs8)*(H2_xx*H2_yy*U2*V2);
        const double termMHD = lattice.wf[k]/(2.*lattice.cs2*lattice.cs2)*(0.5*(BX2+BY2)*pow(sqrt(cx2+cy2), 2)-pow(cxk*BX+cyk*BY,2));
        const double feq_k = lattice.wf[k]*RHO*(1.+first_order+second_order+third_order+fourth_order)+termMHD;

        axx_2 += (f(x, y, k)-feq_k)*H2_xx;
        ayy_2 += (f(x, y, k)-feq_k)*H2_yy;
        axy_2 += (f(x, y, k)-feq_k)*H2_xy;

        f(x, y, k) = feq_k;
      }
      // --- Symmetry
      const double ayx_2 = axy_2;

      // --- RR: build nonequilibrium Hermite coefficients a3 and a4 (isothermal)
      // a3 is fully symmetric, we store only the unique D2 components
      const double axxx_3 = 3.0*U*axx_2;
      const double axxy_3 = 2.0*U*axy_2 + V*axx_2;
      const double axyy_3 = 2.0*V*axy_2 + U*ayy_2;
      const double ayyy_3 = 3.0*V*ayy_2;

      // equilibrium 2nd-order Hermite coefficient (athermal/isothermal):
      // a2_0,αβ = ρ (uα uβ + cs2 δαβ)
 

            const double axxxx_4 = 4.*U*axxx_3 - 6.*U2*axx_2;
            const double axxxy_4 = 3.*U*axxy_3 + V*axxx_3 - 3.*U2*axy_2 - 3.*U*V*axx_2;
            const double axyyy_4 = U*ayyy_3 + 3.*V*axyy_3 - 3.*U*V*ayy_2 - 3.*V2*axy_2;
            const double ayyyy_4 = 4.*U*ayyy_3 - 6.*V2*ayy_2;
            const double axxyy_4 = 2.*U*axyy_3 + 2.*V*axxy_3 - U2*ayy_2 - V2*axx_2 - 4.*U*V*axy_2;

      // --- Now loop over directions: build fneq,reg up to 4 and collide+stream
      for(int k=0; k<lattice.np; k++)
      {

        const double cxk = (double)lattice.cx[k];
        const double cyk = (double)lattice.cy[k];

        // Compact Hermite polynomials for D2 (raw, not normalized by cs)
        // H2:
        const double H2_xx = cxk*cxk - lattice.cs2;
        const double H2_yy = cyk*cyk - lattice.cs2;
        const double H2_xy = cxk*cyk;

        // H3:
        const double H3_xxx = cxk*cxk*cxk - 3.0*lattice.cs2*cxk;
        const double H3_xxy = cxk*cxk*cyk - lattice.cs2*cyk;
        const double H3_xyy = cxk*cyk*cyk - lattice.cs2*cxk;
        const double H3_yyy = cyk*cyk*cyk - 3.0*lattice.cs2*cyk;

        // H4:
        const double cx2 = cxk*cxk, cy2 = cyk*cyk;
        const double H4_xxxx = cx2*cx2 - 6.0*lattice.cs2*cx2 + 3.0*lattice.cs4;
        const double H4_xxxy = cx2*cxk*cyk - 3.0*lattice.cs2*cxk*cyk;
        const double H4_xxyy = cx2*cy2 - lattice.cs2*(cx2 + cy2) + lattice.cs4;
        const double H4_xyyy = cy2*cyk*cxk - 3.0*lattice.cs2*cxk*cyk;
        const double H4_yyyy = cy2*cy2 - 6.0*lattice.cs2*cy2 + 3.0*lattice.cs4;

        // Contractions a2:H2, a3:H3, a4:H4 with symmetry factors
        // a2 contraction: a_xx H_xx + a_yy H_yy + 2 a_xy H_xy
        const double c2 = axx_2*H2_xx + ayy_2*H2_yy + 2.0*axy_2*H2_xy;

        // a3 contraction: a_xxx H_xxx + 3 a_xxy H_xxy + 3 a_xyy H_xyy + a_yyy H_yyy
        const double c3 = axxx_3*H3_xxx + 3.0*axxy_3*H3_xxy + 3.0*axyy_3*H3_xyy + ayyy_3*H3_yyy;

        // a4 contraction: a_xxxx H_xxxx + 4 a_xxxy H_xxxy + 6 a_xxyy H_xxyy + 4 a_xyyy H_xyyy + a_yyyy H_yyyy
        const double c4 = axxxx_4*H4_xxxx + 4.0*axxxy_4*H4_xxxy + 6.0*axxyy_4*H4_xxyy
                        + 4.0*axyyy_4*H4_xyyy + ayyyy_4*H4_yyyy;

        // Regularized nonequilibrium up to order 4:
        const double fneq_reg = lattice.wf[k] * ( (c2)/(2.0*lattice.cs4) + (c3)/(6.0*lattice.cs6) + (c4)/(24.0*lattice.cs8) );

        // Regularized BGK collision:
        // f_post = feq + (1 - 1/tau)*fneq_reg = feq + omega1*fneq_reg
        f(x, y, k) = f(x, y, k) + parameters.omega1 * fneq_reg;

        }

        for(int k=0; k<mlattice.np; k++) {
            gx(x, y, k) = parameters.omega1MHD*gx(x, y, k) + parameters.omegaMHD*mlattice.wf[k]*(BX+3.*mlattice.cy[k]*(V*BX-BY*U));
            gy(x, y, k) = parameters.omega1MHD*gy(x, y, k) + parameters.omegaMHD*mlattice.wf[k]*(BY+3.*mlattice.cx[k]*(U*BY-BX*V));
        }


        double ftemp;
        for(int k=1; k<=lattice.half; k++) {
            ftemp = f(x, y, k);
            f(x, y, k) = f(x, y, (k+lattice.half));
            f(x, y, (k+lattice.half)) = ftemp;
        }

        for(int k=1; k<=mlattice.half; k++) {
            ftemp = gx(x, y, k);
            gx(x, y, k) = gx(x, y, (k + mlattice.half));
            gx(x, y, (k + mlattice.half)) = ftemp;

            ftemp = gy(x, y, k);
            gy(x, y, k) = gy(x, y, (k + mlattice.half));
            gy(x, y, (k + mlattice.half)) = ftemp;
        }
    });
    Kokkos::fence(); 
}

void streamSwap(View3DArray f, View3DArray gx, View3DArray gy, 
    const D2Q9 lattice, const MHD2Q5 mlattice, const Params parameters){

    // Kokkos parallel loop for the lattice Boltzmann algorithm
    Kokkos::parallel_for("StreamSwap",
    Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {parameters.nx, parameters.ny}),
    KOKKOS_LAMBDA(const int x, const int y) {
        int newx, newy;
        double temp;

        for(int k=1; k<=lattice.half; k++) {
            newx = (x+lattice.cx[k] + parameters.nx) % parameters.nx;
            newy = (y+lattice.cy[k] + parameters.ny) % parameters.ny;

            temp = f(x, y, k+lattice.half);
            f(x, y, k+lattice.half) = f(newx, newy, k);
            f(newx, newy, k) = temp;
        }

        for(int k=1; k<=mlattice.half; k++) {
            newx = (x + mlattice.cx[k] + parameters.nx) % parameters.nx;
            newy = (y + mlattice.cy[k] + parameters.ny) % parameters.ny;

            temp = gx(x, y, k+mlattice.half);
            gx(x, y, k+mlattice.half) = gx(newx, newy, k);
            gx(newx, newy, k) = temp;

            temp = gy(x, y, k+mlattice.half);
            gy(x, y, k+mlattice.half) = gy(newx, newy, k);
            gy(newx, newy, k) = temp;
        }
    });
    Kokkos::fence();
}

void compute_properties(View2DArray rho, View2DArray u, View2DArray v, 
                        View2DArray bx, View2DArray by, 
                        View2DArray current, const D2Q9 lattice,
    double &magnetic_enstrophy, double &kinetic_energy,
    double &magnetic_energy, const Params parameters) {


    // Kokkos parallel loop to compute the error
    Kokkos::parallel_reduce("ComputeProperties",
    Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {parameters.nx, parameters.ny}),
    KOKKOS_LAMBDA(const int x, const int y, 
        double& local_kinetic_energy, double& local_magnetic_energy,
        double& local_magnetic_enstrophy) {

            const auto rho_xy = rho(x, y);
            const auto U = u(x, y), V = v(x, y);
            const auto BX = bx(x, y), BY = by(x, y);
            const auto J = current(x, y);

            local_kinetic_energy += 0.5 * rho_xy * (U * U + V * V);
            local_magnetic_energy += 0.5 * (BX * BX + BY * BY);
            local_magnetic_enstrophy += 0.5 * (J * J);
        }, kinetic_energy, magnetic_energy, magnetic_enstrophy
    );

    // Ensure all operations are complete before accessing views
    Kokkos::fence(); 

    const double norm_factor = 1.0 / (parameters.nx * parameters.ny);
    kinetic_energy *= norm_factor;
    magnetic_energy *= norm_factor;
    magnetic_enstrophy *= norm_factor;
}

void compute_max(View2DArray u, View2DArray current, View2DArray vorticity, 
     int &check, double &Jmax, double &Vortmax, const Params parameters) {
    // Compute the maximum vorticity
    using MaxReducer = Kokkos::Max<double>;
    using CheckReducer = Kokkos::Max<int>;

    Kokkos::parallel_reduce("max_arrays",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {parameters.nx, parameters.ny}),
        KOKKOS_LAMBDA(int x, int y, int& local_check,
            double& local_Jmax, double& local_Vortmax) {

            if (fabs(u(x, y)) > 1.0) local_check = 1;

            const double J = sqrt(current(x, y)*current(x, y));
            const double Vort = sqrt(vorticity(x, y)*vorticity(x, y));

            if (J > local_Jmax) local_Jmax = J;
            if (Vort > local_Vortmax) local_Vortmax = Vort;
        }, CheckReducer(check), MaxReducer(Jmax), MaxReducer(Vortmax)
    );
    // std::cout << "----------------" << endl;
    // std::cout << "JM " << Jmax << endl;
    // std::cout << "CH " << check << endl;
}

void compute_enstrophy(View2DArray u, View2DArray v, View2DArray vorticity,
    const D2Q9 lattice, double &kinetic_enstrophy, const Params parameters) {

    // Kokkos parallel loop to compute the error
    Kokkos::parallel_reduce("ComputeEnstrophy",
    Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {parameters.nx, parameters.ny}),
    KOKKOS_LAMBDA(const int x, const int y,  double& local_kinetic_enstrophy) {

        double gradx_of_u = 0.0;
        double grady_of_u = 0.0;
        double gradx_of_v = 0.0;
        double grady_of_v = 0.0;
        
        int newx, newy;
        for (int k = 1; k < lattice.np; k++) {
            newx = (x + lattice.cx[k] + parameters.nx) % parameters.nx;
            newy = (y + lattice.cy[k] + parameters.ny) % parameters.ny;
            gradx_of_u += 3.*lattice.wf[k] * u(newx, newy) * lattice.cx[k];
            grady_of_u += 3.*lattice.wf[k] * u(newx, newy) * lattice.cy[k];
            gradx_of_v += 3.*lattice.wf[k] * v(newx, newy) * lattice.cx[k];
            grady_of_v += 3.*lattice.wf[k] * v(newx, newy) * lattice.cy[k];
        }
        vorticity(x, y) = gradx_of_v - grady_of_u;
        local_kinetic_enstrophy += 0.5 * pow(vorticity(x, y), 2);
        },
    kinetic_enstrophy
    );

    // Ensure all operations are complete before accessing views
    Kokkos::fence();
    kinetic_enstrophy /= (parameters.nx * parameters.ny);
}

double compute_max_divB(View2DArray bx, View2DArray by,
                        const D2Q9 lattice, const Params parameters) {

    using MaxReducer = Kokkos::Max<double>;
    double maxDivB = 0.0;

    Kokkos::parallel_reduce("ComputeMaxDivB",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {parameters.nx, parameters.ny}),
        KOKKOS_LAMBDA(const int x, const int y, double& local_maxDivB) {

            double dBx_dx = 0.0;
            double dBy_dy = 0.0;

            int newx, newy;
            // Same lattice-gradient pattern you use in compute_enstrophy
            for (int k = 1; k < lattice.np; k++) {
                newx = (x + lattice.cx[k] + parameters.nx) % parameters.nx;
                newy = (y + lattice.cy[k] + parameters.ny) % parameters.ny;

                dBx_dx += 3.0 * lattice.wf[k] * bx(newx, newy) * lattice.cx[k];
                dBy_dy += 3.0 * lattice.wf[k] * by(newx, newy) * lattice.cy[k];
            }

            const double divB = (dBx_dx + dBy_dy)*parameters.Scale_magneticfield/parameters.Scale_length;
            const double absDivB = fabs(divB);

            if (absDivB > local_maxDivB) local_maxDivB = absDivB;
        },
        MaxReducer(maxDivB)
    );

    Kokkos::fence();
    return maxDivB;
}

int main(int argc, char *argv[]) {
    // Define the dimensions and views
        const D2Q9 lattice;
    const MHD2Q5 mlattice;
    const Params parameters;
    namespace fs = std::filesystem;
    fs::path dirname = "./RR";
    bool first_write = true;  // Ensures file is cleared only once


    for ( int i = 0; i < argc; i++ ) {
        if (  strcmp( argv[ i ], "-d" ) == 0 ) {
            dirname = argv[ ++i ];
            printf( "Using output directory, %d\n", parameters.nx );
        }
    }
    // Open the output file
    if (fs::exists(dirname)) {
        std::cout << "Directory exists. Overwriting..." << dirname << std::endl;
    }
    else {
        fs::create_directories(dirname);
    }

    printf("v0 = %e\n", parameters.v0);
    
    fs::path output_path;
    fs::path data_path = dirname / "data.txt";
    int check_mach = 0;
    int check = 0;
    double Jmax, Vortmax;
    double kinetic_enstrophy, kinetic_energy, magnetic_energy,
        rho_average, magnetic_enstrophy;

    // Profiling parameters
    double time_init, time_algo;
double divBmax = 0.0;

    Kokkos::initialize(argc, argv); {
        // Create Kokkos Views for fluid arrays
        View3DArray f("f", parameters.nx, parameters.ny, lattice.np);
        View2DArray rho("rho", parameters.nx, parameters.ny);
        View2DArray u("u", parameters.nx, parameters.ny);
        View2DArray v("v", parameters.nx, parameters.ny);
        View2DArray vorticity("vorticity", parameters.nx, parameters.ny);

        auto h_f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f);
        auto h_u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u);
        auto h_v = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
        auto h_rho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rho);
        auto h_vorticity = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vorticity);

        // Create Kokkos Views for magnetic field arrays
        View3DArray gx("gx", parameters.nx, parameters.ny, lattice.np);
        View3DArray gy("gy", parameters.nx, parameters.ny, lattice.np);
        View2DArray bx("bx", parameters.nx, parameters.ny);
        View2DArray by("by", parameters.nx, parameters.ny);
        View2DArray current("current", parameters.nx, parameters.ny);
        
        auto h_gx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gx);
        auto h_gy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gy);
        auto h_bx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bx);
        auto h_by = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), by);
        auto h_current = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), current);

        // Call the Kokkos-enabled initialization function
        {
            Kokkos::Timer timer;
            initial_state(rho, u, v, f, bx, by, gx, gy, lattice, mlattice, parameters);
            Kokkos::fence();
            time_init = timer.seconds();
            Kokkos::deep_copy(h_f, f);
            Kokkos::deep_copy(h_gx, gx);
            Kokkos::deep_copy(h_gy, gy);
        }
        
        {
            Kokkos::Timer timer;
            for(int i=0; i<parameters.nsteps; i++) {
                compute_enstrophy(u, v, vorticity, lattice, kinetic_enstrophy, parameters);

                // Call the Kokkos-enabled algorithm
                algoLB(f, gx, gy, rho, u, v, bx, by, current, lattice, mlattice, parameters);
               streamSwap(f, gx, gy, lattice, mlattice, parameters);
 
                compute_properties(rho, u, v, bx, by, current, lattice, magnetic_enstrophy, kinetic_energy, magnetic_energy, parameters); 

                compute_max(u, current, vorticity, check, Jmax, Vortmax, parameters);
                divBmax = compute_max_divB(bx, by, lattice, parameters);

                if(i%1 == 0){
                    writeData(data_path, i, parameters.Scale_time, Jmax, Vortmax, divBmax,
          kinetic_energy, kinetic_enstrophy, magnetic_energy,
          magnetic_enstrophy, parameters.Scale_vorticity,
          parameters.Scale_energy, parameters.Scale_enstrophy, first_write);
                    first_write = false;
                }
                if(i%parameters.n_out==0)
                    printf("t %lf of %lf. Jmax = %lf. Vortmax = %lf. max|divB| = %1.4lf\n",
                           i*parameters.Scale_time, parameters.nsteps*parameters.Scale_time,
                           Jmax/parameters.Scale_time, Vortmax/parameters.Scale_time, divBmax);

                if(plot_vtk==true && i%parameters.n_out==0){
                    output_path = dirname / ("fluid_t_" + std::to_string(i) + ".vtk");
                    // Copy data from device to host
                    Kokkos::deep_copy(h_rho, rho);
                    Kokkos::deep_copy(h_u, u);
                    Kokkos::deep_copy(h_v, v);
                    Kokkos::deep_copy(h_current, current);
                    Kokkos::deep_copy(h_bx, bx);
                    Kokkos::deep_copy(h_by, by);
                    Kokkos::deep_copy(h_vorticity, vorticity);
                    VTKWriter::write(output_path.string(), parameters.nx, parameters.ny, 
                                        h_current,
                                        h_bx, h_by, 
                                        h_u, h_v, 
                                        h_vorticity, 
                                        parameters.v0, parameters.b0, parameters.Scale_time, parameters.Scale_magneticfield, parameters.Scale_velocity);
                }

                // check the Mach number...if too high, it exits!
                if(check_mach == 1) goto labelA;
            }
            Kokkos::fence();
            time_algo = timer.seconds();
        }
    }
    labelA:
    Kokkos::finalize();

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Timing Results:" << std::endl;
    std::cout << "initialization time: " << time_init << " s" << std::endl;
    std::cout << "algorithm time: " << time_algo << " s" << std::endl;
    return 0;
}