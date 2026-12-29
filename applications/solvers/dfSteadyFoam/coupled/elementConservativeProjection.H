#ifndef ELEMENT_CONSERVATIVE_PROJECTION_H
#define ELEMENT_CONSERVATIVE_PROJECTION_H
#include <vector>
#include <algorithm>
#include <cmath>

// Small weighted equality projection. The basis spans elemental mass rows.
// Scratch storage is allocated once, not once per mesh cell.
class ElementConservativeProjection
{
    int n_,m_;
    std::vector<double> basis_,matrix_,rhs_,weights_;
    double error_;
public:
    ElementConservativeProjection(int n,int m,const std::vector<double>& basis)
    : n_(n),m_(m),basis_(basis),matrix_(m*m),rhs_(m),weights_(n),error_(0) {}
    double error() const {return error_;}
    bool project(std::vector<double>& d,const std::vector<double>& y,double floor)
    {
        std::fill(matrix_.begin(),matrix_.end(),0);
        std::fill(rhs_.begin(),rhs_.end(),0);
        for(int i=0;i<n_;++i)
        {
            weights_[i]=std::max(y[i],floor);
            for(int e=0;e<m_;++e)
            {
                rhs_[e]+=basis_[e*n_+i]*d[i];
                for(int f=0;f<m_;++f)
                    matrix_[e*m_+f]+=weights_[i]*basis_[e*n_+i]*basis_[f*n_+i];
            }
        }
        for(int k=0;k<m_;++k)
        {
            int p=k;
            for(int j=k+1;j<m_;++j)
                if(std::abs(matrix_[j*m_+k])>std::abs(matrix_[p*m_+k]))p=j;
            if(!std::isfinite(matrix_[p*m_+k]) || std::abs(matrix_[p*m_+k])<1e-25)
                return false;
            if(p!=k)
            {
                for(int j=k;j<m_;++j)std::swap(matrix_[p*m_+j],matrix_[k*m_+j]);
                std::swap(rhs_[p],rhs_[k]);
            }
            for(int i=k+1;i<m_;++i)
            {
                const double factor=matrix_[i*m_+k]/matrix_[k*m_+k];
                for(int j=k+1;j<m_;++j)matrix_[i*m_+j]-=factor*matrix_[k*m_+j];
                rhs_[i]-=factor*rhs_[k];
            }
        }
        for(int i=m_-1;i>=0;--i)
        {
            for(int j=i+1;j<m_;++j)rhs_[i]-=matrix_[i*m_+j]*rhs_[j];
            rhs_[i]/=matrix_[i*m_+i];
        }
        double scale=1;
        for(int i=0;i<n_;++i)
        {
            scale=std::max(scale,std::abs(d[i]));
            double z=0;
            for(int e=0;e<m_;++e)z+=basis_[e*n_+i]*rhs_[e];
            d[i]-=weights_[i]*z;
            if(!std::isfinite(d[i]))return false;
        }
        error_=0;
        for(int e=0;e<m_;++e)
        {
            double z=0;
            for(int i=0;i<n_;++i)z+=basis_[e*n_+i]*d[i];
            error_=std::max(error_,std::abs(z));
        }
        return error_<=1e-12*scale;
    }
};
#endif
